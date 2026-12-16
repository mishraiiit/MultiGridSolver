#define BLELLOCH
#define NUMBER_OF_THREADS 1024
#include "MatrixIO.cu"
#include "MatrixAccess.cu"
#include "MatrixOperations.cu"
#include "TicToc.cpp"
#include "GPUDebug.cu"
#include "Aggregation.cu"
#include "BFS.cu"
#include "PrefixSum.cu"
#include <cusparse.h>
#include <string>
#include <vector>
#include <stdlib.h>

int main(int argc, char * argv[]) {

    std::string matrixname;
    double ktg;
    int npass;
    double tou;

    int indent = 4;
  
    if(argc != 5) {
        printf("Invalid arguments.\n");
        printf("First argument should be matrix file in .mtx format.\n");
        printf("Second argument should be the parameter ktg, default value is 10.\n");
        printf("Third argument should be the parameter npass, default value is 2.\n");
        printf("Fourth argument should be the parameter tou, default value is 4.\n");
        exit(1);
    }

    matrixname = argv[1];
    ktg = std::stod(argv[2]);
    npass = std::stoi(argv[3]);
    tou = std::stod(argv[4]);

    if(!(ktg > 2) || npass < 1 || !(tou > 0)) {
        printf("ktg should be greater than 2, npass should be at least 1 and tou should be positive.\n");
        exit(1);
    }

    cusparseHandle_t  cudasparse_handle;
    CHECK_CUSPARSE(cusparseCreate(&cudasparse_handle));

    printLines();
    printConfig();
    printLines();


    TicToc readtime("Read time total", indent);
    readtime.tic();

    // Transpose of the output. Row i contains the nodes of the initial matrix which are in aggregate i.
    MatrixCSR * P_cumm_transpose = NULL;
    std::string filename = "../../matrices/" + matrixname + ".mtx";

    auto A_CSRCPU = readMatrixCPUMemoryCSR(filename); // CSR, CPU
    auto A_CSR = deepCopyMatrixCSRCPUtoGPU(A_CSRCPU); // CSR, GPU

    readtime.toc();

    if(A_CSRCPU->rows != A_CSRCPU->cols) {
        printf("The matrix should be square.\n");
        exit(1);
    }

    const int n_initial = A_CSRCPU->rows;
    const int nnz_initial = A_CSRCPU->nnz;
    freeMatrixCSRCPU(A_CSRCPU);

    // The initial matrix is also needed in the further passes, to check the quality of the aggregates.
    MatrixCSR * const A_initial = A_CSR;

    TicToc cudaalloctime("cudaalloctime", indent);
    cudaalloctime.tic();

    // row_sum[i] is aii - si of the research paper.
    float * row_sum, * row_sum_initial;
    int * ising0, * paired_with, * useful_pairs, * aggregations, * aggregation_count;
    CHECK_CUDA(cudaMalloc(&row_sum, sizeof(float) * n_initial));
    CHECK_CUDA(cudaMalloc(&row_sum_initial, sizeof(float) * n_initial));
    CHECK_CUDA(cudaMalloc(&ising0, sizeof(int) * n_initial));
    CHECK_CUDA(cudaMalloc(&paired_with, sizeof(int) * n_initial));
    CHECK_CUDA(cudaMalloc(&useful_pairs, sizeof(int) * n_initial));
    CHECK_CUDA(cudaMalloc(&aggregations, sizeof(int) * n_initial));
    CHECK_CUDA(cudaMalloc(&aggregation_count, sizeof(int) * n_initial));

    cudaalloctime.toc();

    TicToc main_timer("AGMG Core Algorithm Time", indent);
    main_timer.tic();

    indent += 4;
    for(int pass = 1; pass <= npass; pass++) {

        MatrixCSR * A_shallow_cpu = shallowCopyMatrixCSRGPUtoCPU(A_CSR);
        const int n = A_shallow_cpu->rows;
        const int nnz_now = A_shallow_cpu->nnz;
        free(A_shallow_cpu);
        if(pass > 1 && nnz_now <= nnz_initial / tou) break;

        printLines();
        printInfo(("PASS " + itoa(pass)).c_str(), indent - 4);

        auto neighbour_list = deepCopyMatrixCSRGPUtoGPU(A_CSR);
        auto A_CSC = convertCSRGPU_cudaSparse(A_CSR, cudasparse_handle);
        
        const int number_of_blocks = NUMBER_OF_BLOCKS(n);
        const int number_of_threads = NUMBER_OF_THREADS;

        TicToc rowcolsum("Row Col abs sum", indent);
        rowcolsum.tic();
        computeRowColAbsSum <<<number_of_blocks, number_of_threads>>>
        (A_CSR, A_CSC, ising0, ktg, pass);
        syncGPU();
        rowcolsum.toc();

        TicToc sicomputation("Si computation", indent);
        sicomputation.tic();
        if(pass == 1) {
            computeRowSum<<<number_of_blocks, number_of_threads>>> (A_CSR, A_CSC, row_sum);
            CHECK_CUDA(cudaMemcpy(row_sum_initial, row_sum, sizeof(float) * n, cudaMemcpyDeviceToDevice));
        } else {
            aggregateRowSum<<<number_of_blocks, number_of_threads>>> (P_cumm_transpose, row_sum_initial, row_sum);
        }
        syncGPU();
        sicomputation.toc();

        TicToc bfstime("BFS time...", indent);
        bfstime.tic();
        BFSLevels bfs = bfs_work_efficient(n, A_CSR);
        bfstime.toc();

        TicToc sortcomputation("Sort computation", indent);
        sortcomputation.tic();
        sortNeighbourList<<<number_of_blocks, number_of_threads>>>
        (A_CSR, neighbour_list, row_sum, ktg, ising0, P_cumm_transpose, A_initial, row_sum_initial);
        syncGPU();
        sortcomputation.toc();

        TicToc aggregationtime("Aggregation time", indent);
        aggregationtime.tic();

        // Initialize the paired_with array to -1.
        initialize_array(n, paired_with, -1);

        // We find aggregates level by level, and every kernel runs only on the nodes of its level.
        // Kernels of a stream run one after the other, so synchronization isn't needed in between.
        for(int level = 0; level < bfs.levels(); level++) {
            int level_size = bfs.offsets[level + 1] - bfs.offsets[level];
            aggregation<<<NUMBER_OF_BLOCKS(level_size), number_of_threads>>>
            (level_size, bfs.order + bfs.offsets[level], neighbour_list, paired_with, ising0, bfs.distance);
        }
        syncGPU();
        aggregationtime.toc();

        TicToc get_usefule_pairs_time("Get useful_pairs time", indent);
        get_usefule_pairs_time.tic();
        // Counts one for a pair.
        // useful_pairs[i] = 1 if i is the leader of an aggregate.
        // Leader is defined as the node which is smaller.
        get_useful_pairs<<<number_of_blocks, number_of_threads>>>
        (n, paired_with, useful_pairs);
        syncGPU();

        get_usefule_pairs_time.toc();


        // Computes prefix sum of useful_pairs.
        // In the end on the prefix sum array, we can number the pair by looking at useful_pairs[i] - useful_pairs[i - 1].
        TicToc prefix_sum("Sum kernel", indent);
        prefix_sum.tic();
        prefixSumGPU(useful_pairs, n);

        syncGPU();
        prefix_sum.toc();

        TicToc P_matrix_creation_time("Time to P matrix", indent);
        P_matrix_creation_time.tic();

        int nc;
        // nc is the total number of aggregates.
        // Last element of useful_pairs is the total number of aggregates.
        CHECK_CUDA(cudaMemcpy(&nc, useful_pairs + n - 1,
            sizeof(int), cudaMemcpyDeviceToHost));

        if(nc == 0) {
            printf("All the nodes are strongly diagonally dominant (in G0), so the coarse grid would be empty. "
                "A smoother is enough for this matrix.\n");
            exit(1);
        }

        // Aggregations array would be of size nc, and it will contain the leader of every aggregate.
        mark_aggregations <<<number_of_blocks, number_of_threads>>>
        (n, aggregations, useful_pairs);

        syncGPU();

        // Calculates the size of every aggregate in aggregation_count array.
        get_aggregations_count <<< (nc + NUMBER_OF_THREADS - 1) / NUMBER_OF_THREADS, NUMBER_OF_THREADS >>>
        (nc, aggregations, paired_with, aggregation_count);
        syncGPU();

        // Computes prefix sum of aggregation_count.
        // The last element should sum to be n.
        prefixSumGPU(aggregation_count, nc);

        // nnz_in_p_matrix is the total number of non-zero elements in the P matrix.
        // Last element of aggregation_count is the total number of non-zero elements in the P matrix.
        int nnz_in_p_matrix;
        CHECK_CUDA(cudaMemcpy(&nnz_in_p_matrix, aggregation_count + nc - 1,
            sizeof(int), cudaMemcpyDeviceToHost));
        

        MatrixCSR * P_transpose_shallow_cpu = 
            (MatrixCSR *) malloc(sizeof(MatrixCSR));

        P_transpose_shallow_cpu->rows = nc;
        P_transpose_shallow_cpu->cols = n;
        P_transpose_shallow_cpu->nnz = nnz_in_p_matrix;

        CHECK_CUDA(cudaMalloc(&P_transpose_shallow_cpu->i,
            sizeof(int) * (P_transpose_shallow_cpu->rows + 1)));
        CHECK_CUDA(cudaMalloc(&P_transpose_shallow_cpu->j,
            sizeof(int) * (P_transpose_shallow_cpu->nnz)));
        CHECK_CUDA(cudaMalloc(&P_transpose_shallow_cpu->val,
            sizeof(float) * (P_transpose_shallow_cpu->nnz)));

        assign<<<1,1>>> (&P_transpose_shallow_cpu->i[0], 0);
        create_p_matrix_transpose <<< (nc + NUMBER_OF_THREADS - 1) / NUMBER_OF_THREADS, NUMBER_OF_THREADS>>>
        (nc, aggregations, paired_with, aggregation_count,
            P_transpose_shallow_cpu->i, P_transpose_shallow_cpu->j,
            P_transpose_shallow_cpu->val);
        syncGPU();

        MatrixCSR * P_transpose_gpu;
        CHECK_CUDA(cudaMalloc(&P_transpose_gpu, sizeof(MatrixCSR)));
        CHECK_CUDA(cudaMemcpy(P_transpose_gpu, P_transpose_shallow_cpu, sizeof(MatrixCSR),
            cudaMemcpyHostToDevice));

        syncGPU();
        P_matrix_creation_time.toc();

        TicToc time_transpose("Time taken by matrix products", indent);
        time_transpose.tic();

        MatrixCSR * P_gpu = transposeCSRGPU_cudaSparse(P_transpose_gpu, cudasparse_handle);
        
        MatrixCSR * AP_gpu = spmatrixmult_cudaSparse(A_CSR, P_gpu, cudasparse_handle);
        MatrixCSR * newA_gpu = spmatrixmult_cudaSparse(P_transpose_gpu, AP_gpu, cudasparse_handle);
        freeMatrixCSRGPU(AP_gpu);
        freeMatrixCSRGPU(P_gpu);

        if(P_cumm_transpose == NULL) {
            P_cumm_transpose = P_transpose_gpu;
        } else {
            MatrixCSR * new_P_cumm_transpose = spmatrixmult_cudaSparse(P_transpose_gpu, P_cumm_transpose, cudasparse_handle);
            freeMatrixCSRGPU(P_transpose_gpu);
            freeMatrixCSRGPU(P_cumm_transpose);
            P_cumm_transpose = new_P_cumm_transpose;
        }
        time_transpose.toc();

        free(P_transpose_shallow_cpu);
        CHECK_CUDA(cudaFree(bfs.distance));
        CHECK_CUDA(cudaFree(bfs.order));
        freeMatrixCSRGPU(neighbour_list);
        freeMatrixCSCGPU(A_CSC);
        if(A_CSR != A_initial) freeMatrixCSRGPU(A_CSR);

        printInfo(("Matrix size reduced to : " + itoa(nc)).c_str(), indent);

        A_CSR = newA_gpu;
    }
    printLines();

    MatrixCSR * P_cumm = transposeCSRGPU_cudaSparse(P_cumm_transpose, cudasparse_handle);
    syncGPU();

    main_timer.toc();

    MatrixCSR * P_cumm_cpu = deepCopyMatrixCSRGPUtoCPU(P_cumm);
    writeMatrixCSRCPU(std::string("../../matrices/") + matrixname + \
        std::string("promatrix_gpu.mtx"), P_cumm_cpu);
    freeMatrixCSRCPU(P_cumm_cpu);

    prefixSumGPUFreeBuffer();
    CHECK_CUDA(cudaFree(row_sum));
    CHECK_CUDA(cudaFree(row_sum_initial));
    CHECK_CUDA(cudaFree(ising0));
    CHECK_CUDA(cudaFree(paired_with));
    CHECK_CUDA(cudaFree(useful_pairs));
    CHECK_CUDA(cudaFree(aggregations));
    CHECK_CUDA(cudaFree(aggregation_count));

    freeMatrixCSRGPU(P_cumm);
    freeMatrixCSRGPU(P_cumm_transpose);
    if(A_CSR != A_initial) freeMatrixCSRGPU(A_CSR);
    freeMatrixCSRGPU(A_initial);
    CHECK_CUSPARSE(cusparseDestroy(cudasparse_handle));

    return 0;
}
