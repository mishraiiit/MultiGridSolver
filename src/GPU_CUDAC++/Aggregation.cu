#ifndef AGGREGATION
#define AGGREGATION
#include <math.h>
#include "GPUDebug.cu"

// This is used in G0 computation in the research paper.
// To form the set G0, we need to compute the sum of the absolute values of the elements in the row and column of the matrix (except the diagonal elements).
// This stores whether the element is in G0 or not (in the hash table type structure, ising0[id] = 1 means the element is in G0).
// We are using a two pointer approach here.
__global__ void computeRowColAbsSum(MatrixCSR * matrix_csr, MatrixCSC * matrix_csc, int * ising0, float ktg, int iteration) {

    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id >= matrix_csr->rows)
        return;

    int row_start = matrix_csr->i[id];
    int row_end = matrix_csr->i[id + 1];

    int col_start = matrix_csc->j[id];
    int col_end = matrix_csc->j[id + 1];

    float ans = 0;
    while(row_start < row_end || col_start < col_end) {
        if(row_start < row_end && col_start < col_end) {
            if(matrix_csr->j[row_start] < matrix_csc->i[col_start]) {
                if(matrix_csr->j[row_start] != id)
                    ans += abs(matrix_csr->val[row_start]) / 2;
                row_start++;
            } else if(matrix_csr->j[row_start] > matrix_csc->i[col_start]) {
                if(matrix_csc->i[col_start] != id)
                    ans += abs(matrix_csc->val[col_start]) / 2;
                col_start++;
            } else {
                if(matrix_csr->j[row_start] != id)
                    ans += abs(matrix_csr->val[row_start] + matrix_csc->val[col_start]) / 2;
                row_start++;
                col_start++;
            }
        } 
        else if(row_start < row_end) {
            if(matrix_csr->j[row_start] != id)
                ans += abs(matrix_csr->val[row_start]) / 2;
            row_start++;
        } else {
            if(matrix_csc->i[col_start] != id)
                ans += abs(matrix_csc->val[col_start]) / 2;
            col_start++;
        }
    }
    float aii = getElementMatrixCSR(matrix_csr, id, id);
    float rhs = (ktg / (ktg - 2)) * ans;
    
    if(iteration == 1)
        ising0[id] = aii >= rhs;
    else
        ising0[id] = 0;
}

// Computes aii - si of the research paper, where si = - sum over j != i of (aij + aji) / 2.
// So this is just the mean of the sum of row i and the sum of column i (diagonal included).
__global__ void computeRowSum(MatrixCSR * matrix_csr, MatrixCSC * matrix_csc, float * row_sum) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id >= matrix_csr->rows)
        return;

    float ans = 0;
    for(int i = matrix_csr->i[id]; i < matrix_csr->i[id + 1]; i++)
        ans += matrix_csr->val[i] / 2;
    for(int i = matrix_csc->j[id]; i < matrix_csc->j[id + 1]; i++)
        ans += matrix_csc->val[i] / 2;

    row_sum[id] = ans;
}

// The same quantity for an aggregated matrix: it's the sum of row_sum over the nodes of the aggregate.
// It can't be computed from the aggregated matrix itself, because the couplings with the nodes in G0
// aren't there anymore (the research paper defines si_bar using the initial matrix).
// Row i of members contains the nodes (of the initial matrix) which are in aggregate i.
__global__ void aggregateRowSum(MatrixCSR * members, float * fine_row_sum, float * row_sum) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id >= members->rows)
        return;

    float ans = 0;
    for(int i = members->i[id]; i < members->i[id + 1]; i++)
        ans += fine_row_sum[members->j[i]];
    row_sum[id] = ans;
}

// muij is the function used to compute the allowed pairs in the research paper.
// muij(i, j) = 2 / (1/aii + 1/ajj) / ((- (aij + aji) / 2) + 1 / ( ( 1 / (aii - si)) + (1 / (ajj - sj)) ))
// Returns INFINITY if the pair can't be formed, i.e if aii - si + ajj - sj < 0 or if muij is not positive.
//
// aii - si is exactly 0 for most of the nodes of a discretized PDE, but the computed value is only 0 up
// to rounding errors. So comparing it with 0 would accept or reject pairs at random. Anything smaller than
// PAIR_TOLERANCE times the coupling is considered to be 0 (AGMG does the same with sqrt(machine epsilon)).
#define PAIR_TOLERANCE 3.4e-4f

__host__ __device__ float muij(int i, int j, MatrixCSR * matrix_csr, float * row_sum) {
    float aii = getElementMatrixCSR(matrix_csr, i, i);
    float ajj = getElementMatrixCSR(matrix_csr, j, j);
    float coupling = - (getElementMatrixCSR(matrix_csr, i, j) + getElementMatrixCSR(matrix_csr, j, i)) / 2;

    float di = row_sum[i];
    float dj = row_sum[j];
    float eps = coupling > 0 ? PAIR_TOLERANCE * coupling : 0;

    float den;
    if(fabsf(di) <= eps || fabsf(dj) <= eps) {
        if(di < -eps || dj < -eps) return INFINITY;
        den = coupling;
    } else {
        if(di + dj <= eps) return INFINITY;
        den = coupling + di * dj / (di + dj);
    }
    if(!(den > 0)) return INFINITY;
    return 2 * aii * ajj / (aii + ajj) / den;
}

// For aggregates with more than 2 nodes, muij of the aggregated matrix is only a lower bound of the real
// mu(G). So the research paper (Algorithm 4.3) also checks mu(G) <= ktg on the initial matrix, which is
// what bounds the convergence rate. With D = diag(A_G), that's true if and only if
//     M = (ktg / 2) * A_G - D * (I - 1 * (1' * D * 1)^-1 * 1' * D)
// is nonnegative definite, so we try to compute its Cholesky factorization.
// A_G has the symmetric part of A outside of the diagonal, and its row sums are row_sum.
#define MAX_AGGREGATE_SIZE 16
#define CHOLESKY_TOLERANCE 1e-4

__host__ __device__ bool isAggregateGood(int ci, int cj, MatrixCSR * members, MatrixCSR * fine_matrix, float * fine_row_sum, float ktg) {
    int nodes[MAX_AGGREGATE_SIZE];
    double M[MAX_AGGREGATE_SIZE][MAX_AGGREGATE_SIZE];
    double diagonal[MAX_AGGREGATE_SIZE];

    int size_i = members->i[ci + 1] - members->i[ci];
    int size_j = members->i[cj + 1] - members->i[cj];
    int size = size_i + size_j;
    if(size > MAX_AGGREGATE_SIZE) return false;
    for(int k = 0; k < size_i; k++) nodes[k] = members->j[members->i[ci] + k];
    for(int k = 0; k < size_j; k++) nodes[size_i + k] = members->j[members->i[cj] + k];

    double diagonal_sum = 0;
    for(int r = 0; r < size; r++) {
        diagonal[r] = getElementMatrixCSR(fine_matrix, nodes[r], nodes[r]);
        diagonal_sum += diagonal[r];
        M[r][r] = fine_row_sum[nodes[r]];
    }
    for(int r = 0; r < size; r++) {
        for(int c = 0; c < r; c++) {
            double value = ((double) getElementMatrixCSR(fine_matrix, nodes[r], nodes[c]) +
                            (double) getElementMatrixCSR(fine_matrix, nodes[c], nodes[r])) / 2;
            M[r][c] = ktg / 2 * value + diagonal[r] * diagonal[c] / diagonal_sum;
            M[r][r] -= value;
            M[c][c] -= value;
        }
    }
    for(int r = 0; r < size; r++)
        M[r][r] = ktg / 2 * M[r][r] - diagonal[r] + diagonal[r] * diagonal[r] / diagonal_sum;

    // M is singular if all the row sums are 0, so pivots which are 0 (up to rounding) are okay,
    // as long as the rest of the column is 0 too.
    for(int k = 0; k < size; k++) {
        double tolerance = CHOLESKY_TOLERANCE * diagonal[k];
        if(M[k][k] < -tolerance) return false;
        if(M[k][k] <= tolerance) {
            for(int r = k + 1; r < size; r++)
                if(fabs(M[r][k]) > CHOLESKY_TOLERANCE * sqrt(diagonal[k] * diagonal[r])) return false;
            continue;
        }
        for(int r = k + 1; r < size; r++)
            for(int c = k + 1; c <= r; c++)
                M[r][c] -= M[r][k] * M[c][k] / M[k][k];
    }
    return true;
}

// The CSR matrix is esentially seen as a graph, represented as adjacent list (neighbour_list).
// For every node, this sorts the neighbours by muij, so that while aggregating we can just take the first
// one which is available. neighbour_list->val contains the corresponding muij, and it's INFINITY
// (so these are at the end) for the neighbours with which aggregation shouldn't be formed.
// In the first pass members, fine_matrix and fine_row_sum are not used, and members should be NULL.
__global__ void sortNeighbourList(MatrixCSR * matrix, MatrixCSR * neighbour_list, float * row_sum, float ktg, int * ising0,
    MatrixCSR * members, MatrixCSR * fine_matrix, float * fine_row_sum) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if(id >= matrix->rows)
        return;

    int row_start = matrix->i[id];
    int row_end = matrix->i[id + 1];

    for(int i = row_start; i < row_end; i++) {
        int neighbour = matrix->j[i];
        float mu = INFINITY;
        if(neighbour != id && !ising0[id] && !ising0[neighbour]) {
            mu = muij(id, neighbour, matrix, row_sum);
            if(mu > ktg || (members != NULL && !isAggregateGood(id, neighbour, members, fine_matrix, fine_row_sum, ktg)))
                mu = INFINITY;
        }

        // Insertion sort. Since the graph is sparse, a node doesn't have many neighbours.
        // Values which differ only by rounding errors should be a tie (won by the smallest index),
        // so muij is compared after rounding to 1/16.
        float key = roundf(16 * mu);
        int k = i;
        while(k > row_start && roundf(16 * neighbour_list->val[k - 1]) > key) {
            neighbour_list->j[k] = neighbour_list->j[k - 1];
            neighbour_list->val[k] = neighbour_list->val[k - 1];
            k--;
        }
        neighbour_list->j[k] = neighbour;
        neighbour_list->val[k] = mu;
    }
}

/*
    Comments:
    This is the main function for initial_std::pairwise_aggregation.
    nodes contains the nodes of one BFS level (there are count of them), and only these are processed.
    neighbour_list is the output of sortNeighbourList.
    ising0 contains the node which are to be kept out of aggregation.
    bfs_distance tells the BFS level of every node.

    Output is paired_with array (which tells aggregation of a node with which node).
*/

__global__ void aggregation(int count, int * nodes, MatrixCSR * neighbour_list, int * paired_with, int * ising0, int * bfs_distance) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if(index >= count) return;
    int i = nodes[index];

    // If the node is in G0 or is already paired, we don't need to do anything.
    if(ising0[i] || paired_with[i] != -1) return;

    for(int j = neighbour_list->i[i]; j < neighbour_list->i[i + 1]; j++) {
        // The neighbours are sorted, so nothing after this is allowed either.
        if(neighbour_list->val[j] == INFINITY) break;
        int possible_j = neighbour_list->j[j];
        // If the node is at the same distance, it's possible that in parallel it may be trying to pair
        // with some other node. So this ensures that no other thread/node in parallel takes us (current node).
        if(bfs_distance[i] == bfs_distance[possible_j]) continue;

        // If the pair is allowed, we try to pair the nodes.
        // Also ensuring that no other thread/node in parallel takes this.
        if(atomicCAS(&paired_with[possible_j], -1, i) == -1) {
            paired_with[i] = possible_j;
            return;
        }
    }
    paired_with[i] = i;
}

// This is basically used to get the number of aggregates.
// paired_with[i] contains the node with which i is aggregated.
// So we count 1 for only one from the pair (i, paired_with[i]).
__global__ void get_useful_pairs(int n, int * paired_with, int * useful_pairs) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= n)
        return;
    if(paired_with[i] == -1) {
        useful_pairs[i] = 0;
    } else if(paired_with[i] < i) {
        useful_pairs[i] = 0;
    } else {
        useful_pairs[i] = 1;
    }
}

// Marks the leader of every aggregated in the aggregations array.
// The other can be obtained by just calling the paired_with[] array.
__global__ void mark_aggregations(int n, int * aggregations, int * useful_pairs) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= n) return;

    // This tells if i is the leader of the aggregate.
    int currPrefixAggregateCount = useful_pairs[i];
    int prevPrefixAggregateCount = (i == 0) ? 0 : useful_pairs[i - 1];
    if(currPrefixAggregateCount != prevPrefixAggregateCount) {
        // This tells there is a leader of an aggregate at this index.
        aggregations[currPrefixAggregateCount - 1] = i;
    }
}

// Calculates the size of every aggregate. It's either 1 or 2.
__global__ void get_aggregations_count(int nc, int * aggregations, int * paired_with, int *aggregation_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= nc) return;
    aggregation_count[i] = 1 + (aggregations[i] != paired_with[aggregations[i]]);
}


// Creates P matrix in CSR format (prolongation matrix).
// aggregations[i] is the leader of the aggregate.
__global__ void create_p_matrix_transpose (int nc, int * aggregations, int * paired_with, int * aggregation_count, int * matrix_i, int * matrix_j, float * matrix_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= nc) return;
    matrix_i[i + 1] = aggregation_count[i];

    int first = aggregations[i];
    int second = paired_with[first];

    int prev_sum = (i == 0) ? 0 : aggregation_count[i - 1];

    if(first == second) {
        matrix_j[prev_sum] = first;
        matrix_val[prev_sum] = 1;
    } else {
        matrix_j[prev_sum] = first;
        matrix_j[prev_sum + 1] = second;
        matrix_val[prev_sum] = 1;
        matrix_val[prev_sum + 1] = 1;
    }
}

#endif
