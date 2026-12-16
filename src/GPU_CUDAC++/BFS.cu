#ifndef BFS
#define BFS
#include <vector>
#include "MatrixIO.cu"
#include "MatrixOperations.cu"
#include "PrefixSum.cu"
#include "GPUDebug.cu"

/*
    Description : Result of the BFS.

        int * distance : (GPU) level of every node. Size is n.
        int * order : (GPU) all the nodes, grouped by level. Size is n.
        offsets : (CPU) nodes of level l are order[offsets[l]] ... order[offsets[l + 1] - 1].

    Every node belongs to exactly one level, even if the graph is disconnected.
*/

struct BFSLevels {
    int * distance;
    int * order;
    std::vector<int> offsets;
    int levels() const { return (int) offsets.size() - 1; }
};

__global__ void write_sizes (int total, int * offsets, int * vertices, MatrixCSR * matrix) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= total) return;
    int vertex = vertices[i];
    offsets[i] = matrix->i[vertex + 1] - matrix->i[vertex];
}

// Several vertices can write visited_by[v] at the same time. That's fine, any one of them can win:
// culling runs after this kernel has finished, and keeps v only for the winner.
__global__ void write_edge_fronteir (int total, int * offsets, MatrixCSR * matrix, int * edge_fronteir, int * vertices, int * visited_by) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= total) return;
    int vertex = vertices[i];
    int offset = (i == 0) ? 0 : offsets[i - 1];
    for(int k = matrix->i[vertex]; k < matrix->i[vertex + 1]; k++) {
        int v = matrix->j[k];
        edge_fronteir[offset++] = v;
        if(visited_by[v] == -1) {
            visited_by[v] = vertex;
        }
    }
}

__global__ void culling(int total, int * offsets, int * vertices, int * allowed, MatrixCSR * matrix, int * distance, int * visited_by) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= total) return;
    int vertex = vertices[i];
    int dist = distance[vertex];
    int offset = (i == 0) ? 0 : offsets[i - 1];
    for(int k = matrix->i[vertex]; k < matrix->i[vertex + 1]; k++) {
        int v = matrix->j[k];
        if(visited_by[v] == vertex) {
            allowed[offset++] = 1;
            distance[v] = dist + 1;
        } else {
            allowed[offset++] = 0;
        }
    }
}

__global__ void write_vertex_fronteir (int edge_fronteir_size, int * vertex_fronteir, int * edge_fronteir, int * allowed) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= edge_fronteir_size) return;
    int prev = (i == 0) ? 0 : allowed[i - 1];
    int curr = allowed[i];
    if(prev != curr) {
        vertex_fronteir[prev] = edge_fronteir[i];
    }
}

// Used when the graph is disconnected. A node is a seed if it's unvisited and has no unvisited
// neighbour with a smaller index. Every unvisited component has at least one seed (its smallest
// node), so all the remaining components are searched together instead of one at a time.
__global__ void mark_seeds (int n, MatrixCSR * matrix, int * visited_by, int * is_seed) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= n) return;
    int seed = (visited_by[i] == -1);
    for(int k = matrix->i[i]; seed && k < matrix->i[i + 1]; k++) {
        int v = matrix->j[k];
        if(v < i && visited_by[v] == -1) seed = 0;
    }
    is_seed[i] = seed;
}

// is_seed is the prefix sum of the array written by mark_seeds.
__global__ void write_seeds (int n, int * is_seed, int * vertex_fronteir, int * visited_by, int * distance, int level) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if(i >= n) return;
    int prev = (i == 0) ? 0 : is_seed[i - 1];
    if(prev != is_seed[i]) {
        vertex_fronteir[prev] = i;
        visited_by[i] = -2;
        distance[i] = level;
    }
}

BFSLevels bfs_work_efficient(int n, MatrixCSR * matrix_gpu) {
    printInfo("Work efficient BFS running", 8);

    MatrixCSR * matrix_metadata = shallowCopyMatrixCSRGPUtoCPU(matrix_gpu);
    const int nnz = matrix_metadata->nnz;
    free(matrix_metadata);

    BFSLevels result;
    int * visited_by, * edge_fronteir, * offsets, * allowed;

    CHECK_CUDA(cudaMalloc(&result.order, sizeof(int) * n));
    CHECK_CUDA(cudaMalloc(&result.distance, sizeof(int) * n));
    CHECK_CUDA(cudaMalloc(&visited_by, sizeof(int) * n));
    CHECK_CUDA(cudaMalloc(&offsets, sizeof(int) * n));
    CHECK_CUDA(cudaMalloc(&edge_fronteir, sizeof(int) * nnz));
    // This is indexed by edges in the search, and by nodes when looking for seeds.
    CHECK_CUDA(cudaMalloc(&allowed, sizeof(int) * std::max(n, nnz)));

    initialize_array(n, visited_by, -1);

    // Start from node 0.
    assign<<<1,1>>> (result.order, 0);
    assign<<<1,1>>> (result.distance, 0);
    assign<<<1,1>>> (visited_by, -2);

    result.offsets.push_back(0);
    int visited = 0;
    int vertex_fronteir_size = 1;

    while(true) {
        // The current fronteir is stored in the order array itself, right after the previous levels.
        int * vertex_fronteir = result.order + visited;
        visited += vertex_fronteir_size;
        result.offsets.push_back(visited);
        if(visited == n) break;
        int * next_fronteir = result.order + visited;

        const int current_size = vertex_fronteir_size;
        const int blocks = NUMBER_OF_BLOCKS(current_size);
        int edge_fronteir_size;
        write_sizes <<<blocks, NUMBER_OF_THREADS>>> (current_size, offsets, vertex_fronteir, matrix_gpu);
        prefixSumGPU(offsets, current_size);
        CHECK_CUDA(cudaMemcpy(&edge_fronteir_size, offsets + current_size - 1, sizeof(int), cudaMemcpyDeviceToHost));
        assert(edge_fronteir_size <= nnz);

        vertex_fronteir_size = 0;
        if(edge_fronteir_size > 0) {
            write_edge_fronteir <<<blocks, NUMBER_OF_THREADS>>> (current_size, offsets, matrix_gpu, edge_fronteir, vertex_fronteir, visited_by);
            culling <<<blocks, NUMBER_OF_THREADS>>> (current_size, offsets, vertex_fronteir, allowed, matrix_gpu, result.distance, visited_by);
            prefixSumGPU(allowed, edge_fronteir_size);
            write_vertex_fronteir <<<NUMBER_OF_BLOCKS(edge_fronteir_size), NUMBER_OF_THREADS>>> (edge_fronteir_size, next_fronteir, edge_fronteir, allowed);
            CHECK_CUDA(cudaMemcpy(&vertex_fronteir_size, allowed + edge_fronteir_size - 1, sizeof(int), cudaMemcpyDeviceToHost));
        }

        if(vertex_fronteir_size == 0) {
            // Nothing more is reachable but some nodes are left, so the graph is disconnected.
            mark_seeds <<<NUMBER_OF_BLOCKS(n), NUMBER_OF_THREADS>>> (n, matrix_gpu, visited_by, allowed);
            prefixSumGPU(allowed, n);
            write_seeds <<<NUMBER_OF_BLOCKS(n), NUMBER_OF_THREADS>>> (n, allowed, next_fronteir, visited_by, result.distance, result.levels());
            CHECK_CUDA(cudaMemcpy(&vertex_fronteir_size, allowed + n - 1, sizeof(int), cudaMemcpyDeviceToHost));
            assert(vertex_fronteir_size > 0);
        }
    }
    syncGPU();

    CHECK_CUDA(cudaFree(visited_by));
    CHECK_CUDA(cudaFree(edge_fronteir));
    CHECK_CUDA(cudaFree(offsets));
    CHECK_CUDA(cudaFree(allowed));

    return result;
}

#endif
