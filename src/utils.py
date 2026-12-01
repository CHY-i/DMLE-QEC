import networkx as nx
import numpy as np
from collections import Counter, defaultdict, deque
from math import atan2, pi, log
import scipy
from scipy.sparse import lil_matrix
import torch
import stim
from ldpc.mod2 import row_echelon, row_basis, rank

class rep_dem():
    def __init__(self, dem):
        self.dem = dem
        self.hx, self.lx = PCM(dem)
        self.hz, self.lz = build_dual_matrix(self.hx, self.lx, seperate_dual_l=True)
        self.pebz = get_pseudo_inverse(self.hx)

        assert ((self.hx @ self.hz.T)%2).sum() == 0 
        assert ((self.hx @ self.lz.reshape(-1).T)%2).sum() == 0
        assert ((self.lx.reshape(-1) @ self.lz.reshape(-1))%2) == 1
        assert (self.pebz @ self.hx.T % 2 - np.eye(self.hx.shape[0], self.hx.shape[0])).all() == 0

def _graph_from_parity_matrix(H):
    """Build indexed adjacency list and edge-to-column map from a binary parity matrix."""
    rows, cols = H.shape
    adj = [[] for _ in range(rows)]
    col_to_edge = {}
    edge_nodes = []
    col_nodes = defaultdict(list)
    for r, c in np.argwhere(H):
        col_nodes[int(c)].append(int(r))
    for c, nodes in col_nodes.items():
        if len(nodes) == 2:
            u, v = nodes
            edge_id = len(edge_nodes)
            edge_nodes.append((u, v))
            adj[u].append((v, edge_id))
            adj[v].append((u, edge_id))
            col_to_edge[edge_id] = c
    return adj, col_to_edge, np.array(edge_nodes, dtype=np.int32)


def _spanning_tree_chord_ids(adj, n_nodes, n_edges):
    """DFS spanning tree; return edge ids of non-tree (chord) edges."""
    in_tree = np.zeros(n_edges, dtype=np.bool_)
    seen = [False] * n_nodes
    stack = [0]
    seen[0] = True
    while stack:
        u = stack.pop()
        for v, edge_id in adj[u]:
            if not seen[v]:
                seen[v] = True
                in_tree[edge_id] = True
                stack.append(v)
    return np.flatnonzero(~in_tree)


def _precompute_triangles(adj, n_nodes):
    """All triangle edge-id triples in an undirected simple graph."""
    triangles = []
    for u in range(n_nodes):
        nbrs_u = {v: edge_id for v, edge_id in adj[u]}
        for v, e_uv in adj[u]:
            if v <= u:
                continue
            for w, e_vw in adj[v]:
                e_wu = nbrs_u.get(w)
                if e_wu is not None:
                    triangles.append((e_uv, e_vw, e_wu))
    return triangles


def _min_triangle_orthogonal(triangles, orth_mask):
    """Return the first triangle whose edge set has odd overlap with ``orth_mask``."""
    for e1, e2, e3 in triangles:
        if (int(orth_mask[e1]) + int(orth_mask[e2]) + int(orth_mask[e3])) % 2:
            return {e1, e2, e3}
    return None


def _min_weight_cycle_orthogonal_bfs(adj, n_nodes, orth_mask):
    """
    Minimum-length cycle orthogonal to ``orth_mask`` via lifted-graph BFS.

    Fallback for graphs where the fast triangle shortcut does not apply.
    """
    best_len = None
    best_prev = None
    best_target = None

    for start in range(n_nodes):
        target = start + n_nodes
        dist = [-1] * (2 * n_nodes)
        prev = [-1] * (2 * n_nodes)
        dist[start] = 0
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node == target:
                break
            if best_len is not None and dist[node] >= best_len:
                continue
            base = node if node < n_nodes else node - n_nodes
            lifted = node >= n_nodes
            for nbr, edge_id in adj[base]:
                cross = orth_mask[edge_id]
                if lifted:
                    nxt = nbr if cross else nbr + n_nodes
                else:
                    nxt = nbr + n_nodes if cross else nbr
                if dist[nxt] == -1:
                    dist[nxt] = dist[node] + 1
                    prev[nxt] = node
                    queue.append(nxt)

        path_len = dist[target]
        if path_len != -1 and (best_len is None or path_len < best_len):
            best_len = path_len
            best_prev = prev
            best_target = target

    path = []
    cur = best_target
    while cur != -1:
        path.append(cur)
        cur = best_prev[cur]
    path.reverse()

    nodes = [p if p < n_nodes else p - n_nodes for p in path]
    edge_ids = set()
    for i in range(len(nodes) - 1):
        u, v = nodes[i], nodes[i + 1]
        for nbr, edge_id in adj[u]:
            if nbr == v:
                if edge_id in edge_ids:
                    edge_ids.remove(edge_id)
                else:
                    edge_ids.add(edge_id)
                break
    return edge_ids


def _min_weight_cycle_orthogonal(adj, n_nodes, orth_mask, triangles):
    """Minimum cycle orthogonal to ``orth_mask``; triangle fast-path with BFS fallback."""
    cycle = _min_triangle_orthogonal(triangles, orth_mask)
    if cycle is not None:
        return cycle
    return _min_weight_cycle_orthogonal_bfs(adj, n_nodes, orth_mask)


def _edge_ids_to_node_cycle(edge_ids, edge_nodes):
    """Convert cycle edge ids into an ordered node list."""
    graph = defaultdict(list)
    for edge_id in edge_ids:
        u, v = map(int, edge_nodes[edge_id])
        graph[u].append(v)
        graph[v].append(u)

    start = int(edge_nodes[next(iter(edge_ids))][0])
    cycle = [start]
    prev = None
    cur = start
    while True:
        nbrs = [x for x in graph[cur] if x != prev]
        if not nbrs:
            break
        nxt = nbrs[0]
        if nxt == start and len(cycle) > 2:
            break
        cycle.append(nxt)
        prev, cur = cur, nxt
        if len(cycle) > len(edge_ids) + 5:
            break
    return cycle


def _minimum_cycle_basis_fast(adj, n_nodes, edge_nodes):
    """Unweighted minimum cycle basis via de Pina's algorithm."""
    n_edges = edge_nodes.shape[0]
    triangles = _precompute_triangles(adj, n_nodes)
    chord_ids = _spanning_tree_chord_ids(adj, n_nodes, n_edges)
    orth_masks = []
    for edge_id in chord_ids:
        mask = np.zeros(n_edges, dtype=np.bool_)
        mask[edge_id] = True
        orth_masks.append(mask)

    cycles = []
    while orth_masks:
        base = orth_masks.pop()
        cycle_edge_ids = _min_weight_cycle_orthogonal(adj, n_nodes, base, triangles)
        cycles.append(_edge_ids_to_node_cycle(cycle_edge_ids, edge_nodes))

        updated = []
        for orth in orth_masks:
            parity = 0
            for edge_id in cycle_edge_ids:
                parity ^= int(orth[edge_id])
            if parity:
                updated.append(np.logical_xor(orth, base))
            else:
                updated.append(orth)
        orth_masks = updated

    return cycles


def build_dual_matrix(pcm, l, seperate_dual_l=False):
    pcm_l = np.vstack([pcm, np.atleast_2d(l)])
    compact_var = pcm_l.sum(0) % 2
    H = np.vstack([compact_var.reshape(1, -1), pcm_l])
    rows, cols = H.shape

    adj, col_to_edge, edge_nodes = _graph_from_parity_matrix(H)
    cycles = _minimum_cycle_basis_fast(adj, rows, edge_nodes)

    hz = np.zeros((len(cycles), cols), dtype=np.int8)
    for i, cycle in enumerate(cycles):
        for k in range(len(cycle)):
            u, v = cycle[k], cycle[(k + 1) % len(cycle)]
            for nbr, edge_id in adj[u]:
                if nbr == v:
                    hz[i, col_to_edge[edge_id]] = 1
                    break

    lz = hz.sum(0) % 2
    lz[: cols // 2] = 0

    if seperate_dual_l:
        return hz, lz
    return np.vstack([hz, lz.reshape(1, -1)])


def get_pseudo_inverse(H):
   
    H = np.array(H, dtype=int)
    m, n = H.shape
    

    temp_H = H.copy()
    pivots = []
    row = 0
    
    for col in range(n):
        if row >= m:
            break
            

        pivot_candidates = np.where(temp_H[row:, col] == 1)[0]
        
        if len(pivot_candidates) == 0:
            continue 
            

        pivot_row = row + pivot_candidates[0]
        temp_H[[row, pivot_row]] = temp_H[[pivot_row, row]]
        
        pivots.append(col)
        

        idx = np.where(temp_H[:, col] == 1)[0]
        idx = idx[idx != row] 
        temp_H[idx] ^= temp_H[row]
        
        row += 1


    if len(pivots) < m:
        raise ValueError(f"Matrix is not full row rank. Rank={len(pivots)}, Rows={m}")


    A = H[:, pivots]
    

    aug = np.hstack([A, np.eye(m, dtype=int)])

    for i in range(m):

        if aug[i, i] == 0:
            swap_candidates = np.where(aug[i+1:, i] == 1)[0]
            if len(swap_candidates) == 0:
                raise ValueError("Singular submatrix encountered.")
            swap_row = i + 1 + swap_candidates[0]
            aug[[i, swap_row]] = aug[[swap_row, i]]
        

        idx = np.where(aug[:, i] == 1)[0]
        idx = idx[idx != i] 
        aug[idx] ^= aug[i] 
        

    A_inv = aug[:, m:]
    
    H_inv = np.zeros((n, m), dtype=int)
    H_inv[pivots, :] = A_inv
    
    return H_inv.T






class rep_cir():
    def __init__(self, d, r):
        self.d = d # number of data qubits
        self.r = r # number of rounds
        self.n = 3*(d-1)*r+d
        self.m = (d-1)*(r+1)
        self.hx, self.hz, self.lx, self.lz = self.gen_rep_cir() # hx: parity check; hz: dual of hx; lx: logical check; lz: logical error.
        self.pure_error_basis()

    def gen_rep_cir(self):
        r = self.r
        d = self.d - 1 # number of ancilla qubits
        l=d+1
        n = 3*(l-1)*r+l
        mx = (l-1)*(r+1)
        mz = n-mx-1
        assert mz == (2*l-2)*r
        Hz=np.zeros((mz, n))
        Hx_Lx=np.zeros((mx+1, n))
        Lz=np.zeros(n)

        self.E = []

        self.boundary_nodes = []
        for i in range(mx):
            if (i+1)%d==0:
                self.boundary_nodes.append(i)
                self.E.append([i])
                if int(i/d) != r:
                    self.E.append([i, i+d-1])
                    self.E.append([i, i+d])

            else:
                self.E.append([i, i+1])
                if i%d==0: 
                    if int(i/d) != r:
                        self.E.append([i, i+d])
                    self.E.append([-1, i])
                    self.boundary_nodes.append(i)
                
                elif i%d !=0 and int(i/d) != r:
                    self.E.append([i, i+d-1])
                    self.E.append([i, i+d])

        self.single_error = []
        for i in range(n):
            Hx_Lx[self.E[i], i] = 1
            if len(self.E[i]) == 1:
                self.single_error.append(i)
            elif -1 in self.E[i]:
                self.single_error.append(i)
        Hx = Hx_Lx[:-1]
        Lx = Hx_Lx[-1]       
        Lz[-l:]=1
        # print(E)

        for i in range(mz):
            a, b = int(i/2), i%2
            if b ==  0:
                if i%(2*l-2) == 0:

                    if int(i/(2*l-2)) == r-1:
                        Hz[i, (i+a+1, i+a+2, i+a+3*d+1)] = 1
                        # print(i, i+a+1, i+a+2, i+a+3*d+1)
                    else:
                        Hz[i, (i+a+1, i+a+2, i+a+3*d+2)] = 1
                        # print(i, i+a+1, i+a+2, i+a+3*d+2)
                else:
                    if i > (r-1)*(2*l-2)+2:
                        # print(i, int((mz-i)/2))
                        Hz[i, (i+a+1, i+a+2, n-1-int((mz-i)/2))] = 1
                        # print(i, i+a+1, i+a+2, n-1-int((mz-i)/2))
                    else:
                        Hz[i, (i+a+1, i+a+2, i+a+3*(d-1))] = 1
                        # print(i, i+a+1, i+a+2, i+a+3*(d-1))
            else:
                if i%(2*l-2) == 1:
                    Hz[i, (3*a, 3*a+1, 3*a+4)] = 1
                    # print(i, 3*a, 3*a+1, 3*a+4)
                elif (i+1)%(2*l-2) == 0:
                    if i == mz-1:
                        Hz[i, (3*a, 3*a+2, n-1)] = 1
                        # print(i, 3*a, 3*a+2, n-1)
                    else:
                        Hz[i, (3*a, 3*a+2, 3*a+3*d)] = 1
                        # print(i, 3*a, 3*a+2, 3*a+3*d)
                else:
                    Hz[i, (3*a, 3*a+2, 3*a+4)] = 1
                    # print(i, 3*a, 3*a+2, 3*a+4)


        assert ((Hx@Hz.T)%2).sum() == 0
        assert ((Lx@Hz.T)%2).sum() == 0
        assert ((Lz@Hx.T)%2).sum() == 0
        assert ((Lz@Lx.T)%2).sum() == 1
        return  Hx, Hz, Lx, Lz

    def pure_error_basis(self):
        n = self.n
        dm = self.d - 1
        self.pebz = np.zeros((dm*(self.r+1), n))
        self.pebz[self.boundary_nodes, self.single_error] = 1
        
        for i in range(self.m):
            if i not in self.boundary_nodes:
                dis = abs(i - np.array(self.boundary_nodes))
                mdis = np.min(dis)
                eidx = np.argmin(dis)
                didx = self.boundary_nodes[eidx]
                self.pebz[i, self.single_error[eidx]] = 1

                for j in range(mdis):
                    # print('mdis:', mdis)
                    if i > didx:
                        # print(didx+j, didx+j+1)
                        self.pebz[i, np.where(self.hx[[didx+j,didx+j+1]].sum(0)==2)[0]] = 1
                        
                    else:
                        # print(didx-j, didx-j-1)
                        self.pebz[i, np.where(self.hx[[didx-j,didx-j-1]].sum(0)==2)[0]] = 1
        
        assert (self.hx @ self.pebz.T % 2 - np.eye(self.m, self.m)).all() == 0
 

    def reorder(self, dem, rotated_graph=True):
        d=self.d-1
        if rotated_graph == False:
            E1 = []
            for i, e in enumerate(dem[:dem.num_errors]):
                Dec = e.targets_copy()
                edge1 = []
                for j in range(len(Dec)):
                    D = str(Dec[j])
                    if D.startswith('D'):
                        idx = int(D[1:])
                        edge1.append(idx)
                    if D.startswith('L'):
                        idx = int(D[1:])
                        edge1.append(-1)
                edge1.sort()
                # order.append(E.index(edge1))
                E1.append(edge1) 
        elif rotated_graph == True:
            dorder = [(d-i%d-1)+int(i/d)*d for i in range(dem.num_detectors)]
            E1 = []
            detectors = []
            for i, e in enumerate(dem[:dem.num_errors]):
                Dec = e.targets_copy()
                edge1 = []
                for j in range(len(Dec)):
                    D = str(Dec[j])
                    if D.startswith('D'):
                        idx = int(D[1:])
                        row = int(idx/d)
                        cul = d-idx%d-1
                        nidx = d*row+cul
                        
                        edge1.append(nidx)
                        if nidx not in detectors:
                            detectors.append(nidx)
                    if D.startswith('L'):
                        idx = int(D[1:])
                        edge1.append(-1)
                edge1.sort()
      
                E1.append(edge1)
 
        eorder = []
        for i in range(self.n):
            index = self.E.index(E1[i])
            eorder.append(index)

        
        if rotated_graph == False:
            self.hx = self.hx[:, eorder]
            self.pebz = self.pebz[:, eorder]
            self.hz = self.hz[:, eorder]
            self.lx = self.hx[:, eorder]
            self.lz = self.hz[:, eorder]

        elif rotated_graph == True:
            self.hx = self.hx[:, eorder]
            self.hx = self.hx[dorder, :]
            self.pebz = self.pebz[:, eorder]
            self.pebz = self.pebz[dorder, :]
            assert (self.hx @ self.pebz.T % 2 - np.eye(self.m, self.m)).all() == 0

            self.hz = self.hz[:, eorder]
            self.lx = self.lx[eorder]
            self.lz = self.lz[eorder]

            assert ((self.hx @ self.hz.T)%2).sum() == 0
            assert ((self.lx @ self.hz.T)%2).sum() == 0
            assert ((self.lz @ self.hx.T)%2).sum() == 0
            assert ((self.lx @ self.lz.T)%2).sum() == 1
            return eorder, dorder



def get_error_rates(dem):
    """One probability per ``error`` instruction, in DEM traversal order (repeat blocks expanded)."""
    er = []
    for instruction in dem.flattened():
        if instruction.type == "error":
            er.append(instruction.args_copy()[0])
    return np.array(er, dtype=np.float64)

def get_weights(dem):
    er = []
    for instruction in dem.flattened():
        if instruction.type == "error":
            er.append(instruction.args_copy()[0])
    return np.array(np.log((1-np.array(er))/np.array(er)))
   

class KacWardSolution:
    def __init__(self, adj_matrix) -> None:
        adj = scipy.sparse.csr_matrix(adj_matrix)
        graph = nx.from_scipy_sparse_array(adj)
        is_planar, _ = nx.check_planarity(graph)
        if not is_planar:
            raise ValueError("The graph is not planar, the KacWard solution does not apply.")
        pos = nx.planar_layout(graph)
        self.n, self.m = graph.number_of_nodes(), graph.number_of_edges()
        di_edge_list = sum([[(i,j), (j,i)] for (i,j) in graph.edges()], start=[])
        self.di_edge_dict = {edge:idx for idx, edge in enumerate(di_edge_list)}
        self.nonbacktrack = scipy.sparse.lil_matrix(
            (2*self.m, 2*self.m), dtype=np.complex128
        ) # the non-backtracking matrix of size 2m x 2m
        for i, j in di_edge_list:
            for k in graph.neighbors(j):
                if k != i:
                    self.nonbacktrack[self.di_edge_dict[(i,j)], self.di_edge_dict[(j,k)]] = \
                        np.exp(1J/2. * compute_angle(pos[i], pos[j], pos[k]))
        pass

    def torch_logZ(self, weights):
        # Compute diagonal matrix D (sparse in PyTorch)
        dtype = weights.dtype
        if dtype == torch.float64:
            cdtype = torch.complex128
        else:
            cdtype = torch.complex64
        D_diag = torch.tanh(weights)
        D = torch.diag_embed(D_diag).to(cdtype)
        logZ = 0.5 * torch.log(torch.cosh(weights)).sum(1)
        logZ = logZ + self.n * torch.log(torch.tensor(2.0, dtype=dtype, device=weights.device))
        nonbacktrack = torch.tensor(self.nonbacktrack.toarray(), dtype=cdtype, device=weights.device)

        # Compute A matrix
        A = torch.eye(2*self.m, dtype=cdtype, device=weights.device) - torch.einsum('ij,bjk->bik', nonbacktrack, D)
        logdet = torch.log(torch.det(A)+1e-20)  
        logdet = logdet.real
        logZ = logZ + 0.5 * logdet
        return logZ
  
  
def logcosh(x):
    return np.abs(x) + np.log(1+np.exp(-2.0*np.abs(x))) - np.log(2.0)
    
def compute_angle(i,j,k):
    """ return angle difference between (ij) and (jk) (or, in other words, k to j and j to i), giving the 2D coordinates of the points.
    """ 
    k2j = j-k
    j2i = i-j
    return (atan2(k2j[1],k2j[0]) - atan2(j2i[1],j2i[0]) + pi)%(2.0*pi) - pi

def minmax(x, y):
    return min(x, y), max(x, y)

def construct_kac_ward_solution(generate_matrix):
    n = generate_matrix.shape[0]
    edges_dict = {}
    for m in range(generate_matrix.shape[1]):
        edge = generate_matrix[:, m].nonzero()[0]
        assert len(edge) <= 2, print('non planar graph')
        if len(edge) == 1:
            if (edge[0], n) not in edges_dict.keys():
                edges_dict[(edge[0], n)] = [m]
            else:
                edges_dict[(edge[0], n)].append(m)
        else:
            assert edge[0] < edge[1]
            if (edge[0], edge[1]) not in edges_dict.keys():
                edges_dict[(edge[0], edge[1])] = [m]
            else:
                edges_dict[(edge[0], edge[1])].append(m)
    g = nx.from_edgelist(edges_dict.keys())
    kwsolution = KacWardSolution(nx.adjacency_matrix(g, nodelist=np.arange(n+1)))
    return kwsolution, edges_dict

def torch_rep_cir_log_coset_p(operator, solution:KacWardSolution, edges_dict, error_rates):
    if len(operator.shape) < 2:
        operator = operator.unsqueeze(0)

    weight = 0.5*torch.log((1-error_rates)/error_rates)
    weights = weight*(1-2*operator)
    
    weights_nonbacktrack = torch.stack([
        torch.sum(weights[:, edges_dict[minmax(*edge)]], dim=1) for edge in solution.di_edge_dict
    ], dim=1) 

    logZ = solution.torch_logZ(weights_nonbacktrack)

    constants = 0.5* torch.log(error_rates*(1-error_rates)).sum() - log(2)
    logZ += constants
    return logZ

def exact_coset_prob(summation_var, operator, error_rates):
    if operator.dtype != torch.long:
        operator = operator.long()

    m = summation_var.shape[0]
    bitstrings = torch.tensor(
        [list(map(int, bin(x)[2:].zfill(m))) for x in range(2**m)]
    , dtype=torch.long)

    operators = (bitstrings @ torch.tensor(summation_var).T + operator) % 2

    prob_matrix = torch.stack([1-error_rates, error_rates], axis=1)
    prob_matrix_expanded = prob_matrix.unsqueeze(0)  # [1, n, 2]
    

    operators_expanded = operators.unsqueeze(-1)  # [b, n, 1]
    selected_probs = torch.gather(prob_matrix_expanded, dim=2, index=operators_expanded)
    coset_prob = selected_probs.squeeze(-1).prod(dim=1).sum(0)
    return coset_prob


def numerical_gradient(logp, pe, er, index, eps=1e-5):
    x_plus = er.clone()
    x_minus = er.clone()
    x_plus[index] += eps
    x_minus[index] -= eps
    return (logp(pe, x_plus) - logp(pe, x_minus)) / (2 * eps)


def PCM(dem):

    pcm = np.zeros([dem.num_detectors, dem.num_errors])
    l = np.zeros([dem.num_observables, dem.num_errors])

    error_idx = 0
    for e in dem.flattened():
        if e.type != "error":
            continue
        Dec = e.targets_copy()

        for j in range(len(Dec)):
            D = str(Dec[j])
            if D.startswith('D'):
                idx = int(D[1:])
                pcm[idx, error_idx] = 1.#e.args_copy()[0]

            elif D.startswith('L'):
                idx = int(D[1:])
                l[idx, error_idx] = 1
        error_idx += 1

    if error_idx != dem.num_errors:
        raise ValueError(f"Parsed {error_idx} errors, expected {dem.num_errors}")

    non_zero_rows = np.where(pcm.sum(axis=1) != 0)[0]
    pcm = pcm[non_zero_rows, :]
    return  pcm, l

def update_dem(dem, ers):
    """Return a copy of ``dem`` (flattened) whose error probabilities are replaced by ``ers``."""
    if isinstance(ers, torch.Tensor):
        ers = ers.detach().cpu().numpy()
    ers = np.asarray(ers, dtype=np.float64).reshape(-1)
    if ers.shape[0] != dem.num_errors:
        raise ValueError(
            f"update_dem: len(ers)={ers.shape[0]} != dem.num_errors={dem.num_errors}"
        )
    new_dem = stim.DetectorErrorModel()
    error_idx = 0
    for instruction in dem.flattened():
        if instruction.type == "error":
            new_dem.append(stim.DemInstruction(
                "error",
                args=[float(ers[error_idx])],
                targets=instruction.targets_copy(),
            ))
            error_idx += 1
        else:
            new_dem.append(instruction)
    if error_idx != ers.shape[0]:
        raise ValueError(f"Updated {error_idx} DEM errors, got {ers.shape[0]} error rates")
    return new_dem

def subsamples(ds, d, r, dem):
    '''
    det : detector-idices in original rep
    em : error-indices in original rep (after merge)
    er : error rates of sub-rep (after merge)
    merge_e : indices of merged em in sub-rep, indices of two original ems in original rep
    '''
    n = dem.num_errors
    ns = d-ds+1
    subsample = {}.fromkeys(range(ns))
    
    for i in range(ns):
        subsample[i] = ({'det':[], 'em':[], 'er':[], 'merge_e':[]})
        for k in range(r+1):
            for j in range(ds-1):
                subsample[i]['det'].append(i+j+k*(d-1))

        detectors = subsample[i]['det']
        for j, e in enumerate(dem[:n]):
            if j not in subsample[i]['em']:
                Dec = e.targets_copy()
                if len(Dec) == 1 and str(Dec[0]).startswith('D') :
                    if int(str(Dec[0])[1:]) in detectors:
                        subsample[i]['em'].append(j)
                        subsample[i]['er'].append(e.args_copy()[0])
                else:
                    D0 = int(str(Dec[0])[1:])
                    D1 = int(str(Dec[1])[1:])
                    if str(Dec[0]).startswith('D') and str(Dec[1]).startswith('L') and D0 in detectors:
                        subsample[i]['em'].append(j)
                        subsample[i]['er'].append(e.args_copy()[0])
                    elif str(Dec[0]).startswith('D') and str(Dec[1]).startswith('D'):
                        if D0 in detectors and D1 in detectors:
                            subsample[i]['em'].append(j)
                            subsample[i]['er'].append(e.args_copy()[0])
                        elif  D0 not in detectors and D1 in detectors:
                            if D1-D0==1:
                                subsample[i]['em'].append(j)
                                # subsample[i]['em'].append((j, j-3*(d-1)+2)) 
                                if D1 == detectors[0]:
                                    subsample[i]['er'].append(e.args_copy()[0])
                                else:
                                    subsample[i]['er'].append(e.args_copy()[0]*(1-dem[j-3*(d-1)+2].args_copy()[0]) + (1-e.args_copy()[0])*dem[j-3*(d-1)+2].args_copy()[0])
                                    subsample[i]['merge_e'].append((subsample[i]['em'].index(j), j, j-3*(d-1)+2))         
                        elif  D0 in detectors and D1 not in detectors:
                            if D1-D0==1:
                                subsample[i]['em'].append(j)
                                if D0 == detectors[-1]:
                                    subsample[i]['er'].append(e.args_copy()[0])
                                else:
                                    subsample[i]['em'].insert(-1, j+1)
                                    subsample[i]['er'].append(dem[j+1].args_copy()[0])
                                    subsample[i]['er'].append(e.args_copy()[0]*(1-dem[j+2].args_copy()[0]) + (1-e.args_copy()[0])*dem[j+2].args_copy()[0])                     
                                    subsample[i]['merge_e'].append((subsample[i]['em'].index(j), j, j+2))
                    else:
                        None

    return subsample


def subsample_d3_pcms(d, r, print_info=False, return_edge_masks=False):
    """Decompose a standard simulated surface code into overlapping d=3 sub-codes.

    For d=5 this produces 5 d=3 sub-PCMs: four corner windows plus one center
    window. The return format matches `subsample_d5_pcms`.
    """
    sc_circuit = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z",
        distance=d,
        rounds=r,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
    )
    dem = sc_circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
    return subsample_d3_pcms_from_circuit(
        sc_circuit,
        dem,
        d=d,
        print_info=print_info,
        return_edge_masks=return_edge_masks,
    )

def extract_layer_coordinates(dem):
    """
    Extract coordinates from layer 0 and layer 1 of a DEM.
    
    Args:
        dem: DetectorErrorModel object
        
    Returns:
        tuple: (layer0_coords, layer1_coords_set)
            - layer0_coords: List of (x, y) coordinates from layer 0 (z=0)
            - layer1_coords_set: Set of (x, y) coordinates from layer 1 (z=1)
    """
    dem_flat = dem.flattened()
    
    # Extract all coordinates from layer 1 (whole lattice knowledge)
    layer1_coords = set()
    for instruction in dem_flat:
        if isinstance(instruction, stim.DemInstruction):
            if instruction.type == "detector":
                args = instruction.args_copy()
                if len(args) >= 3:
                    x, y, z = int(args[0]), int(args[1]), int(args[2])
                    if z == 1:  # Layer 1
                        layer1_coords.add((x, y))
    
    # Extract all coordinates from layer 0
    layer0_coords = []
    for instruction in dem_flat:
        if isinstance(instruction, stim.DemInstruction):
            if instruction.type == "detector":
                args = instruction.args_copy()
                if len(args) >= 3:
                    x, y, z = int(args[0]), int(args[1]), int(args[2])
                    if z == 0:  # Layer 0
                        coord = (x, y)
                        if coord not in layer0_coords:
                            layer0_coords.append(coord)
    
    return layer0_coords, layer1_coords




def generate_compactified_pcm_from_seperated_dem(dem: stim.DetectorErrorModel):
    '''The 'decompose_errors' must be True'''
    num_detectors = dem.num_detectors
    # key: 节点对元组, value: { 'sources': 指令索引集合, 'probs': 概率列表 }
    edge_map = {} 
    
    ignored_hyperedges_indices = []

    for i, instruction in enumerate(dem):
        if instruction.type != "error":
            continue

        prob = instruction.args_copy()[0] 
        all_targets = instruction.targets_copy()

        all_parts = []
        current_part = []
        for t in all_targets:
            if t.is_separator():
                if current_part:
                    all_parts.append(current_part)
                current_part = []
            elif t.is_relative_detector_id():
                current_part.append(t.val)
        if current_part:
            all_parts.append(current_part)

        if not all_parts:
            continue

 
        is_graphlike = (len(all_parts[0]) <= 2)
        has_decomposition = (len(all_parts) > 1)

        if not is_graphlike and not has_decomposition:
            # 这是一个没有分解建议的超边，根据 PyMatching 规则忽略
            ignored_hyperedges_indices.append(i)
            continue

        for part in all_parts:
            if len(part) <= 2 and len(part) > 0:
                pair = tuple(sorted(part))
                if pair not in edge_map:
                    edge_map[pair] = {"sources": set(), "probs": []}
                
                edge_map[pair]["sources"].add(i)
                edge_map[pair]["probs"].append(prob)

    # --- 3. 构建 PCM 和映射表 ---
    unique_pairs = list(edge_map.keys())
    num_new_edges = len(unique_pairs)
    pcm_compactified = lil_matrix((num_detectors, num_new_edges), dtype=int)
    edges_mapping = []
    error_probs = []
    for idx, pair in enumerate(unique_pairs):
        # 填充 PCM
        for node in pair:
            pcm_compactified[node, idx] = 1
        
        # 计算合并后的概率（奇数项概率和公式）
        probs = edge_map[pair]["probs"]
        combined_p = 0.5 * (1 - np.prod(1 - 2 * np.array(probs)))

        edges_mapping.append({
            "new_edge_id": idx,
            "nodes": pair,
            "combined_probability": combined_p,
            "source_hyperedge_indices": sorted(list(edge_map[pair]["sources"]))
        })
        error_probs.append(combined_p)
    if ignored_hyperedges_indices:
        print(f"注意：忽略了 {len(ignored_hyperedges_indices)} 条无分解建议的超边。")
        
    return pcm_compactified.tocsc(), edges_mapping


def broadcast_dem(origin_dem, broadcast_time_layer, repeat_chunk, objective_dem_for_test=None):
    """Broadcast a short DEM by repeating its final bulk chunk.

    This mirrors the broadcast rule used by DMLE-QEC for Google memory
    experiments. For an origin DEM with max detector time `T`, the final two
    layers `T-1,T` are treated as the tail, and the chunk immediately before
    the tail is repeated until the target max time is reached.
    """
    dem_flat = origin_dem.flattened()
    detector_coords = {}
    original_detectors = []
    original_errors = []
    coords_to_old_id = {}
    max_time = 0

    for instruction in dem_flat:
        if instruction.type == "detector":
            args = instruction.args_copy()
            if len(args) < 3:
                continue
            x, y, t = int(args[0]), int(args[1]), int(args[2])
            max_time = max(max_time, t)
            det_id = None
            for target in instruction.targets_copy():
                if target.is_relative_detector_id():
                    det_id = target.val
                    break
            if det_id is None:
                continue
            detector_coords[det_id] = (x, y, t)
            coords_to_old_id[(x, y, t)] = det_id
            original_detectors.append({"x": x, "y": y, "t": t, "id": det_id})
        elif instruction.type == "error":
            original_errors.append(instruction)

    broadcast_time_layer = int(broadcast_time_layer)
    repeat_chunk = int(repeat_chunk)
    boundary_layer = max_time - 1
    pattern_start_layer = boundary_layer - repeat_chunk
    base_limit = boundary_layer - 1
    total_shift = broadcast_time_layer - max_time

    if repeat_chunk <= 0:
        raise ValueError("repeat_chunk must be positive")
    if total_shift <= 0:
        raise ValueError(
            f"Target time {broadcast_time_layer} must be greater than origin max time {max_time}"
        )
    if total_shift % repeat_chunk != 0:
        raise ValueError(
            f"Total shift {total_shift} is not a multiple of repeat_chunk {repeat_chunk}"
        )

    num_repeats = total_shift // repeat_chunk
    sorted_detectors = sorted(original_detectors, key=lambda item: (item["t"], item["id"]))
    new_detectors = []
    id_map = {}

    def add_detector(x, y, t):
        new_id = len(new_detectors)
        new_detectors.append({"x": x, "y": y, "t": t, "id": new_id})
        return new_id

    def add_overlap_mapping(det, copy_key, new_id):
        if det["t"] != pattern_start_layer + repeat_chunk:
            return
        start_key = (det["x"], det["y"], pattern_start_layer)
        if start_key in coords_to_old_id:
            id_map[(coords_to_old_id[start_key], copy_key)] = new_id

    for det in sorted_detectors:
        if det["t"] <= base_limit:
            new_id = add_detector(det["x"], det["y"], det["t"])
            id_map[(det["id"], 0)] = new_id
            add_overlap_mapping(det, 1, new_id)

    for k in range(1, num_repeats + 1):
        for det in sorted_detectors:
            if pattern_start_layer <= det["t"] <= base_limit:
                new_id = add_detector(det["x"], det["y"], det["t"] + k * repeat_chunk)
                id_map[(det["id"], k)] = new_id
                add_overlap_mapping(det, k + 1, new_id)

    for det in sorted_detectors:
        if det["t"] >= boundary_layer:
            new_id = add_detector(det["x"], det["y"], det["t"] + total_shift)
            id_map[(det["id"], "end")] = new_id

    def get_mapped_id(old_id, copy_key):
        if (old_id, copy_key) in id_map:
            return id_map[(old_id, copy_key)]

        x, y, t = detector_coords[old_id]
        equiv_key = (x, y, t + repeat_chunk)
        if equiv_key not in coords_to_old_id:
            return None

        equiv_id = coords_to_old_id[equiv_key]
        if copy_key == "end":
            return get_mapped_id(old_id, num_repeats)
        if isinstance(copy_key, int) and copy_key > 0:
            return get_mapped_id(equiv_id, copy_key - 1)
        return None

    new_errors = []

    def add_error_using_map(targets, copy_key, instruction_args):
        new_targets = []
        has_detector_target = False
        for target in targets:
            if target.is_relative_detector_id():
                current_key = copy_key
                if copy_key == "end" and (target.val, "end") not in id_map:
                    current_key = num_repeats
                new_id = get_mapped_id(target.val, current_key)
                if new_id is None:
                    return
                new_targets.append(stim.DemTarget.relative_detector_id(new_id))
                has_detector_target = True
            else:
                new_targets.append(target)
        if has_detector_target:
            new_errors.append(stim.DemInstruction("error", instruction_args, new_targets))

    for instruction in original_errors:
        targets = instruction.targets_copy()
        current_times = [
            detector_coords[target.val][2]
            for target in targets
            if target.is_relative_detector_id()
        ]
        if not current_times:
            continue
        max_t = max(current_times)

        if max_t <= base_limit:
            add_error_using_map(targets, 0, instruction.args_copy())
        if pattern_start_layer <= max_t <= base_limit:
            for k in range(1, num_repeats + 1):
                add_error_using_map(targets, k, instruction.args_copy())
        if max_t >= boundary_layer:
            add_error_using_map(targets, "end", instruction.args_copy())

    output_dem = stim.DetectorErrorModel()
    for err in new_errors:
        output_dem.append(err)
    for det in sorted(new_detectors, key=lambda item: item["id"]):
        output_dem.append(
            stim.DemInstruction(
                "detector",
                [det["x"], det["y"], det["t"]],
                [stim.DemTarget.relative_detector_id(det["id"])],
            )
        )
    if objective_dem_for_test is not None:
        def _error_multiset(d):
            return sorted(
                (tuple(str(t) for t in inst.targets_copy()), float(inst.args_copy()[0]))
                for inst in d.flattened() if inst.type == "error"
            )
        got, want = _error_multiset(output_dem), _error_multiset(objective_dem_for_test)
        same_structure = [g[0] for g in got] == [w[0] for w in want]
        print(f"broadcast_dem check: {len(got)} errors vs {len(want)} in the reference; "
              f"same mechanisms: {same_structure}")
    return output_dem

# ---------------------------------------------------------------------------
# Patchwise (subsample) estimation: detector-coordinate tools, d=5 / d=3 windows,
# and the short-round source DEM used for broadcasting.
# ---------------------------------------------------------------------------

def _coord_triples(coord):
    values = list(coord)
    if len(values) < 3:
        return []
    end = len(values) - (len(values) % 3)
    return [values[i:i + 3] for i in range(0, end, 3)]


def _canonical_detector_xyz(coord):
    """Reduce a detector coordinate list to one canonical (x, y, t).

    For Google-style memory detectors with multiple triples, use:
      - time from the first triple (the current detector layer),
      - spatial position from the last triple.

    This matches the intended simplification used for downstream subsampling.
    """
    triples = _coord_triples(coord)
    if not triples:
        raise ValueError(f"Detector coordinate has no complete triples: {coord}")
    first_x, first_y, first_t = triples[0]
    last_x, last_y, _ = triples[-1]
    return (
        int(round(last_x)),
        int(round(last_y)),
        int(round(first_t)),
    )


def _first_layer_xy_set(detector_coordinates):
    first_layer = set()
    for coord in detector_coordinates.values():
        x, y, t = _canonical_detector_xyz(coord)
        if t == 0:
            first_layer.add((x, y))
    return first_layer


def _reference_first_layer_xy_set(d):
    circuit = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z",
        distance=int(d),
        rounds=1,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    return _first_layer_xy_set(circuit.get_detector_coordinates())


def _reference_d7r1_first_layer_xy_set():
    return _reference_first_layer_xy_set(7)


def _find_xy_transform_to_reference(detector_coordinates, reference_d=7):
    source = sorted(_first_layer_xy_set(detector_coordinates))
    target = _reference_first_layer_xy_set(reference_d)
    if len(source) != len(target) or not source:
        return lambda x, y: (int(round(x)), int(round(y)))

    if set(source) == target:
        return lambda x, y: (int(round(x)), int(round(y)))

    for a in range(-2, 3):
        for b in range(-2, 3):
            for c in range(-2, 3):
                for d in range(-2, 3):
                    if a * d - b * c == 0:
                        continue
                    transformed = [(a * x + b * y, c * x + d * y) for x, y in source]
                    for tx, ty in target:
                        ox = tx - transformed[0][0]
                        oy = ty - transformed[0][1]
                        mapped = {(u + ox, v + oy) for u, v in transformed}
                        if mapped == target:
                            return (
                                lambda x, y, a=a, b=b, c=c, d=d, ox=ox, oy=oy:
                                (int(round(a * x + b * y + ox)), int(round(c * x + d * y + oy)))
                            )

    return lambda x, y: (int(round(x)), int(round(y)))


def _matching_detector_rows(detector_coordinates, target_xy, xy_transform):
    rows = []
    for d_idx, coord in detector_coordinates.items():
        x, y, _ = _canonical_detector_xyz(coord)
        if xy_transform(x, y) in target_xy:
            rows.append(d_idx)
    return sorted(set(rows))


class DetectorCoordinateProxy:
    """Minimal circuit-like wrapper exposing detector coordinates."""

    def __init__(self, detector_coordinates):
        self._detector_coordinates = {
            int(k): tuple(float(x) for x in v)
            for k, v in detector_coordinates.items()
        }

    def get_detector_coordinates(self):
        return dict(self._detector_coordinates)


def detector_layer_counts(detector_coordinates):
    counts = {}
    for coord in detector_coordinates.values():
        _, _, t = _canonical_detector_xyz(coord)
        counts[t] = counts.get(t, 0) + 1
    return dict(sorted(counts.items()))


def crop_detector_coordinates(detector_coordinates, keep_layers):
    keep_layers = [int(layer) for layer in keep_layers]
    time_map = {old_t: new_t for new_t, old_t in enumerate(keep_layers)}
    kept_old_ids = []
    new_detector_coordinates = {}
    old_to_new = {}

    for old_id in sorted(detector_coordinates):
        x, y, old_t = _canonical_detector_xyz(detector_coordinates[old_id])
        if old_t not in time_map:
            continue
        new_id = len(kept_old_ids)
        kept_old_ids.append(old_id)
        old_to_new[old_id] = new_id
        new_detector_coordinates[new_id] = (
            float(x),
            float(y),
            float(time_map[old_t]),
        )

    return {
        "keep_layers": keep_layers,
        "time_map": time_map,
        "kept_old_ids": kept_old_ids,
        "old_to_new": old_to_new,
        "new_detector_coordinates": new_detector_coordinates,
    }


def crop_detection_events(detection_events, kept_old_ids):
    kept_old_ids = np.asarray(kept_old_ids, dtype=np.int64)
    if isinstance(detection_events, torch.Tensor):
        return detection_events.index_select(
            dim=1, index=torch.as_tensor(kept_old_ids, device=detection_events.device)
        )
    return detection_events[:, kept_old_ids]


def crop_dem_by_detector_coordinates(dem, detector_coordinates, keep_layers):
    crop = crop_detector_coordinates(detector_coordinates, keep_layers)
    keep_set = set(crop["kept_old_ids"])
    old_to_new = crop["old_to_new"]

    new_dem = stim.DetectorErrorModel()
    kept_error_count = 0
    dropped_mixed_error_count = 0
    dropped_outside_error_count = 0

    for inst in dem:
        if inst.type != "error":
            continue

        det_targets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        kept_flags = [det in keep_set for det in det_targets]

        if det_targets:
            if all(kept_flags):
                new_targets = []
                for target in inst.targets_copy():
                    if target.is_relative_detector_id():
                        new_targets.append(
                            stim.DemTarget.relative_detector_id(old_to_new[target.val])
                        )
                    else:
                        new_targets.append(target)
                new_dem.append(
                    stim.DemInstruction("error", inst.args_copy(), new_targets)
                )
                kept_error_count += 1
            elif any(kept_flags):
                dropped_mixed_error_count += 1
            else:
                dropped_outside_error_count += 1
        else:
            new_dem.append(inst)
            kept_error_count += 1

    for new_id in sorted(crop["new_detector_coordinates"]):
        new_dem.append(
            stim.DemInstruction(
                "detector",
                list(crop["new_detector_coordinates"][new_id]),
                [stim.DemTarget.relative_detector_id(new_id)],
            )
        )

    crop.update(
        {
            "dem": new_dem,
            "kept_error_count": kept_error_count,
            "dropped_mixed_error_count": dropped_mixed_error_count,
            "dropped_outside_error_count": dropped_outside_error_count,
        }
    )
    return crop


def parse_dem_coordinates_and_errors(dem):
    detector_coords = {}
    errors = []
    for inst in dem.flattened():
        if inst.type == "detector":
            args = inst.args_copy()
            if len(args) < 3:
                continue
            det_id = None
            for target in inst.targets_copy():
                if target.is_relative_detector_id():
                    det_id = target.val
                    break
            if det_id is not None:
                detector_coords[det_id] = _canonical_detector_xyz(args)
        elif inst.type == "error":
            errors.append(inst)
    return detector_coords, errors


def build_broadcast_source_coordinates(detector_coordinates, keep_layers):
    """Build canonical coordinates for a short broadcast-source dataset.

    This is used for the experimental detection-event columns. It keeps the
    requested old detector layers and rewrites their times to consecutive
    short-source layers.
    """
    return crop_detector_coordinates(detector_coordinates, keep_layers)


def extract_broadcast_source_dem(dem, source_rounds, bulk_layer):
    """Extract a short DEM that is a source for `broadcast_dem`.

    This is not a simple detector-layer projection. For Google d7 memory DEMs
    with one-round middle bulk repetition, the short source keeps:

    - base/pattern mechanisms with max detector time <= `bulk_layer`
    - tail mechanisms with max detector time >= `source_rounds - 1`

    Tail mechanisms can reference the last bulk layer before the tail. Those
    references are folded onto the short source bulk layer, matching the overlap
    convention used by DMLE-QEC's forward `broadcast_dem`.
    """
    detector_coords, errors = parse_dem_coordinates_and_errors(dem)
    source_tail = int(source_rounds) - 1
    source_final = int(source_rounds)
    source_last_bulk = int(source_rounds) - 2
    bulk_layer = int(bulk_layer)

    short_layer_map = {
        0: 0,
        1: 1,
        bulk_layer: 2,
        source_last_bulk: 2,
        source_tail: 3,
        source_final: 4,
    }

    new_detectors = []
    coord_to_new_id = {}

    def add_detector(x, y, t):
        key = (int(x), int(y), int(t))
        if key in coord_to_new_id:
            return coord_to_new_id[key]
        new_id = len(new_detectors)
        coord_to_new_id[key] = new_id
        new_detectors.append((key[0], key[1], key[2], new_id))
        return new_id

    for _old_id, (x, y, old_t) in sorted(detector_coords.items()):
        if old_t in (0, 1, bulk_layer, source_tail, source_final):
            add_detector(x, y, short_layer_map[old_t])

    def map_detector(old_id):
        x, y, old_t = detector_coords[old_id]
        if old_t not in short_layer_map:
            return None
        return coord_to_new_id.get((x, y, short_layer_map[old_t]))

    out = stim.DetectorErrorModel()
    kept_error_count = 0
    skipped_error_count = 0
    kept_by_max_t = Counter()

    for inst in errors:
        det_targets = [
            t.val for t in inst.targets_copy() if t.is_relative_detector_id()
        ]
        if not det_targets:
            out.append(inst)
            kept_error_count += 1
            continue

        times = [detector_coords[det][2] for det in det_targets]
        max_t = max(times)
        is_base = max_t <= bulk_layer
        is_tail = max_t >= source_tail
        if not (is_base or is_tail):
            skipped_error_count += 1
            continue

        new_targets = []
        ok = True
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                new_id = map_detector(target.val)
                if new_id is None:
                    ok = False
                    break
                new_targets.append(stim.DemTarget.relative_detector_id(new_id))
            else:
                new_targets.append(target)

        if not ok:
            skipped_error_count += 1
            continue

        out.append(stim.DemInstruction("error", inst.args_copy(), new_targets))
        kept_error_count += 1
        kept_by_max_t[max_t] += 1

    for x, y, t, new_id in sorted(new_detectors, key=lambda item: item[3]):
        out.append(
            stim.DemInstruction(
                "detector",
                [x, y, t],
                [stim.DemTarget.relative_detector_id(new_id)],
            )
        )

    return {
        "dem": out,
        "kept_error_count": kept_error_count,
        "skipped_error_count": skipped_error_count,
        "kept_by_max_t": dict(sorted(kept_by_max_t.items())),
        "short_layer_map": dict(sorted(short_layer_map.items())),
    }


def _full_edge_mask_for_rows(pcm, rows, columns):
    """Return a mask selecting subgraph error columns whose full support is inside rows."""
    if len(columns) == 0:
        return np.zeros(0, dtype=bool)
    rows = np.asarray(rows, dtype=int)
    columns = np.asarray(columns, dtype=int)
    visible_support = np.asarray(pcm[rows, :][:, columns].sum(axis=0)).reshape(-1)
    full_support = np.asarray(pcm[:, columns].sum(axis=0)).reshape(-1)
    return visible_support == full_support


def subsample_d5_pcms(d, r, print_info=False, return_edge_masks=False):
    """Decompose a d=7 surface code into 5 overlapping d=5 sub-codes.

    Uses the d=5 template coordinate matching strategy (same as subsample_d3_pcms):
    - d=5 standalone surface code has 24 spatial coordinates (z=1 layer)
    - template center is at (5, 5)
    - 5 windows (4 corners + 1 center) cover the full d=7 grid
    - each sub-PCM has exactly 120 detectors (= standard d=5 r=5 structure)

    Args:
        d: distance of the original surface code (should be 7)
        r: number of rounds
        print_info: if True, print detailed decomposition info

    Returns:
        tuple: (sub_pcms, sub_dets, sub_errors)
            - sub_pcms: list of 5 PCM sub-matrices
            - sub_dets: list of detector index arrays in original d=7
            - sub_errors: list of error index arrays in original d=7
    """
    if d != 7:
        raise ValueError(f"subsample_d5_pcms only supports d=7, got d={d}")

    # d=5 template coordinates (z=1 layer of standalone d=5 surface code)
    d5_template_coords = np.array([
        [0, 4], [0, 8], [2, 0], [2, 2], [2, 4], [2, 6], [2, 8],
        [4, 2], [4, 4], [4, 6], [4, 8], [4, 10],
        [6, 0], [6, 2], [6, 4], [6, 6], [6, 8],
        [8, 2], [8, 4], [8, 6], [8, 8], [8, 10],
        [10, 2], [10, 6]
    ])
    d5_center = np.array([5, 5])

    # 5 window centers (4 corners + 1 center), spacing = 4
    centers = [(5, 5), (9, 5), (5, 9), (9, 9), (7, 7)]

    # Standard d=5 detector counts per time layer
    # z=0: 12, z=1..r: 24 each, z=r+1: 12 → total = 12 + 24*(r) + 12 = 24*(r+1)? No, for r rounds there are r+1 intervals
    # Actually: z=0 (init, 12), z=1..r (bulk, 24 each), z=r+1 (final, 12) but dem has z=0..r
    # Standalone d=5 r=5: z=0:12, z=1:24, z=2:24, z=3:24, z=4:24, z=5:12 → total 120
    expected_total = 12 + 24 * (r - 1) + 12  # = 12 + 24*(r-1) + 12 = 24*(r-1) + 24

    sc_circuit = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z",
        distance=d,
        rounds=r,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        after_reset_flip_probability=0.01,
    )
    dem = sc_circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
    pcm_d, _ = PCM(dem)
    coors_d = sc_circuit.get_detector_coordinates()

    sub_pcms = []
    sub_errors = []
    sub_dets = []
    sub_full_masks = []
    total_edges = set()

    for i, (cx, cy) in enumerate(centers):
        offset = np.array([cx, cy]) - d5_center
        det_coors = d5_template_coords + offset

        rows = []
        for idx in range(len(det_coors)):
            dx, dy = det_coors[idx]
            for d_idx, coord in coors_d.items():
                cx_d, cy_d = int(coord[0]), int(coord[1])
                if cx_d == dx and cy_d == dy:
                    rows.append(d_idx)
        rows = sorted(set(rows))

        non_zero_columns = np.nonzero(pcm_d[rows].sum(0))[0]
        sub_pcm = pcm_d[rows, :][:, non_zero_columns]
        full_mask = _full_edge_mask_for_rows(pcm_d, rows, non_zero_columns)

        sub_dets.append(rows)
        sub_pcms.append(sub_pcm)
        sub_errors.append(non_zero_columns)
        sub_full_masks.append(full_mask)
        total_edges = total_edges | set(non_zero_columns)

        if print_info:
            nte = len(non_zero_columns)
            des = np.count_nonzero((pcm_d[rows].sum(0) % 2))
            print(f'sub[{i}] center=({cx},{cy}): dets={len(rows)}, pcm={sub_pcm.shape}, '
                  f'errs={nte}, dangling={des}, internal={nte-des}')

    if print_info:
        print(f'\nOriginal d={d} PCM shape: {pcm_d.shape}')
        print(f'Total unique errors covered: {len(total_edges)} / {pcm_d.shape[1]}')
        print(f'Uncovered errors: {pcm_d.shape[1] - len(total_edges)}')
        print(f'Number of d=5 sub-codes: {len(sub_pcms)}')

    if return_edge_masks:
        return sub_pcms, sub_dets, sub_errors, sub_full_masks
    return sub_pcms, sub_dets, sub_errors


def _d3_template_coords():
    return np.array([
        [2, 0],
        [2, 2],
        [4, 2],
        [6, 2],
        [0, 4],
        [2, 4],
        [4, 4],
        [4, 6],
    ])


def _d3_window_centers(d):
    if d < 3 or d % 2 == 0:
        raise ValueError(f"d3 subsampling requires an odd distance >= 3, got d={d}")

    layers = (d - 1) // 2
    centers = []
    for layer in range(layers, 0, -1):
        layer_index = layers - layer
        first_center = np.array([3 + 2 * layer_index, 3 + 2 * layer_index])
        for i in range(layer ** 2):
            center = first_center + np.array([4 * (i % layer), 4 * (i // layer)])
            center_tuple = (int(center[0]), int(center[1]))
            if center_tuple not in centers:
                centers.append(center_tuple)
    return centers


def subsample_d3_pcms_from_circuit(
    circuit,
    dem,
    d,
    print_info=False,
    check_coverage=True,
    return_edge_masks=False,
):
    """Build overlapping d=3 sub-PCMs from a circuit/DEM pair.

    This is the d=5 -> d=3 analogue of `subsample_d5_pcms_from_circuit`.
    It also works for larger odd d, using the same concentric d=3 window
    placement rule inherited from the original DMLE-QEC implementation.
    """
    d3_template_coords = _d3_template_coords()
    d3_center = np.array([3, 3])
    centers = _d3_window_centers(int(d))

    pcm_d, _ = PCM(dem)
    coors_d = circuit.get_detector_coordinates()
    xy_transform = _find_xy_transform_to_reference(coors_d, reference_d=d)

    sub_pcms = []
    sub_errors = []
    sub_dets = []
    sub_full_masks = []
    total_edges = set()

    for i, (cx, cy) in enumerate(centers):
        offset = np.array([cx, cy]) - d3_center
        det_coors = d3_template_coords + offset
        target_xy = {tuple(xy) for xy in det_coors.tolist()}
        rows = _matching_detector_rows(coors_d, target_xy, xy_transform)

        non_zero_columns = np.nonzero(pcm_d[rows].sum(0))[0]
        sub_pcm = pcm_d[rows, :][:, non_zero_columns]
        full_mask = _full_edge_mask_for_rows(pcm_d, rows, non_zero_columns)

        sub_dets.append(rows)
        sub_pcms.append(sub_pcm)
        sub_errors.append(non_zero_columns)
        sub_full_masks.append(full_mask)
        total_edges = total_edges | set(non_zero_columns)

        if print_info:
            nte = len(non_zero_columns)
            des = np.count_nonzero((pcm_d[rows].sum(0) % 2))
            print(f'sub[{i}] center=({cx},{cy}): dets={len(rows)}, pcm={sub_pcm.shape}, '
                  f'errs={nte}, dangling={des}, internal={nte-des}')

    if check_coverage and len(total_edges) != pcm_d.shape[1]:
        raise ValueError(
            f"Subsampled d=3 PCMs cover {len(total_edges)} / {pcm_d.shape[1]} error terms. "
            "Check detector coordinate mapping before training."
        )

    if print_info:
        print(f'\nOriginal PCM shape: {pcm_d.shape}')
        print(f'Original dangling edges: {np.count_nonzero((pcm_d.sum(0) % 2))}')
        print(f'Total unique errors covered: {len(total_edges)} / {pcm_d.shape[1]}')
        print(f'Uncovered errors: {pcm_d.shape[1] - len(total_edges)}')
        print(f'Number of d=3 sub-codes: {len(sub_pcms)}')

    if return_edge_masks:
        return sub_pcms, sub_dets, sub_errors, sub_full_masks
    return sub_pcms, sub_dets, sub_errors


def subsample_d5_pcms_from_circuit(circuit, dem, print_info=False, return_edge_masks=False):
    """Build the same 5 overlapping d=5 sub-PCMs from an arbitrary d=7 circuit/DEM pair."""
    d5_template_coords = np.array([
        [0, 4], [0, 8], [2, 0], [2, 2], [2, 4], [2, 6], [2, 8],
        [4, 2], [4, 4], [4, 6], [4, 8], [4, 10],
        [6, 0], [6, 2], [6, 4], [6, 6], [6, 8],
        [8, 2], [8, 4], [8, 6], [8, 8], [8, 10],
        [10, 2], [10, 6]
    ])
    d5_center = np.array([5, 5])
    centers = [(5, 5), (9, 5), (5, 9), (9, 9), (7, 7)]

    pcm_d, _ = PCM(dem)
    coors_d = circuit.get_detector_coordinates()
    xy_transform = _find_xy_transform_to_reference(coors_d, reference_d=7)

    sub_pcms = []
    sub_errors = []
    sub_dets = []
    sub_full_masks = []
    total_edges = set()

    for i, (cx, cy) in enumerate(centers):
        offset = np.array([cx, cy]) - d5_center
        det_coors = d5_template_coords + offset
        target_xy = {tuple(xy) for xy in det_coors.tolist()}
        rows = _matching_detector_rows(coors_d, target_xy, xy_transform)

        non_zero_columns = np.nonzero(pcm_d[rows].sum(0))[0]
        sub_pcm = pcm_d[rows, :][:, non_zero_columns]
        full_mask = _full_edge_mask_for_rows(pcm_d, rows, non_zero_columns)

        sub_dets.append(rows)
        sub_pcms.append(sub_pcm)
        sub_errors.append(non_zero_columns)
        sub_full_masks.append(full_mask)
        total_edges = total_edges | set(non_zero_columns)

        if print_info:
            nte = len(non_zero_columns)
            des = np.count_nonzero((pcm_d[rows].sum(0) % 2))
            print(f'sub[{i}] center=({cx},{cy}): dets={len(rows)}, pcm={sub_pcm.shape}, '
                  f'errs={nte}, dangling={des}, internal={nte-des}')

    if len(total_edges) != pcm_d.shape[1]:
        raise ValueError(
            f"Subsampled d=5 PCMs cover {len(total_edges)} / {pcm_d.shape[1]} error terms. "
            "Check detector coordinate mapping before training."
        )

    if print_info:
        print(f'\nOriginal PCM shape: {pcm_d.shape}')
        print(f'Total unique errors covered: {len(total_edges)} / {pcm_d.shape[1]}')
        print(f'Uncovered errors: {pcm_d.shape[1] - len(total_edges)}')
        print(f'Number of d=5 sub-codes: {len(sub_pcms)}')

    if return_edge_masks:
        return sub_pcms, sub_dets, sub_errors, sub_full_masks
    return sub_pcms, sub_dets, sub_errors



def order_to_tree(inputs: list[list[int]], output: list[int], order) -> dict:
    """Convert a pairwise contraction order into the nested tree used by ``contract``.

    ``inputs[k]`` are the index labels of the k-th tensor and ``output`` the labels kept in
    the result. Each step ``(i, j)`` of ``order`` contracts the tensors currently stored at
    positions ``i`` and ``j`` and stores the result at ``i`` (the convention of artensor).
    The returned dict has the layout of the OMEinsumContractionOrders json files in ``path/``.
    """
    if len(order) != len(inputs) - 1:
        raise ValueError(f"an order over {len(inputs)} tensors needs {len(inputs) - 1} steps, got {len(order)}")

    # Number of live tensors carrying each label: a label is summed over as soon as the
    # tensor being formed is the only one left with it (this also covers hyperedges).
    count = defaultdict(int)
    for labels in inputs:
        for label in labels:
            count[label] += 1
    keep = set(output)

    nodes = {k: ({"isleaf": True, "tensorindex": k + 1}, list(labels)) for k, labels in enumerate(inputs)}
    for i, j in order:
        if i == j or i not in nodes or j not in nodes:
            raise ValueError(f"invalid contraction step {(i, j)}")
        left, ix = nodes[i]
        right, jx = nodes.pop(j)
        for label in set(ix) & set(jx):
            count[label] -= 1
        iy = [label for label in dict.fromkeys(ix + jx) if label in keep or count[label] > 1]
        nodes[i] = ({"isleaf": False, "eins": {"ixs": [ix, jx], "iy": iy}, "args": [left, right]}, iy)

    (root, iy), = nodes.values()
    if set(iy) != keep:
        raise ValueError(f"the contraction ends with labels {iy}, expected {list(output)}")
    root["eins"]["iy"] = list(output)
    return {"inputs": [list(labels) for labels in inputs], "output": list(output), "slices": [],
            "label-type": "Int64", "tree": root}


def contract(tree, tensors: list[torch.Tensor]) -> torch.Tensor:
    """Contract tensors according to the optimized tree."""
    return _contract_recursive(tree, tensors)


def _contract_recursive(tree_dict: dict, tensors: list[torch.Tensor]) -> torch.Tensor:
    # Check for leaf node: has tensorindex but no args
    if "tensorindex" in tree_dict and "args" not in tree_dict:
        return tensors[tree_dict["tensorindex"]-1]
    args = [_contract_recursive(arg, tensors) for arg in tree_dict["args"]]
    ixs_raw = tree_dict["eins"]["ixs"]
    iy_raw = tree_dict["eins"]["iy"]

    # Julia NestedEinsum can have "through labels" — labels that appear in ixs
    # but not as dimensions of the child tensor (they were contracted earlier).
    # We need to expand child tensors with missing dimensions.
    expanded_args = []
    for ix, t in zip(ixs_raw, args):
        if len(ix) > t.ndim:
            # Find which labels are missing from tensor
            # The contracted labels were removed from the tensor but still in ixs
            # We need to add back singleton dims for each missing label
            # Simple heuristic: add dims at the end for each extra label
            n_extra = len(ix) - t.ndim
            for _ in range(n_extra):
                t = t.unsqueeze(-1)
        expanded_args.append(t)
    return _einsum_int(ixs_raw, iy_raw, expanded_args)


def _einsum_int(ixs: list[list[int]], iy: list[int], tensors: list[torch.Tensor]) -> torch.Tensor:
    """Execute einsum with integer index labels."""
    allow_ascii = list(range(65, 90)) + list(range(97, 122))  # A-Z, a-z
    uniquelabels = list(set(sum(ixs, start=[]) + iy))
    label_map = {l: chr(allow_ascii[i]) for i, l in enumerate(uniquelabels)}
    inputs = ",".join("".join(label_map[l] for l in ix) for ix in ixs)
    output = "".join(label_map[l] for l in iy)
    return torch.einsum(f"{inputs}->{output}", *tensors)
    

if __name__ == "__main__":
    None
