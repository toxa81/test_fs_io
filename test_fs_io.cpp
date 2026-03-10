#include <omp.h>

#include <iostream>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <random>

#include "cmd_args.hpp"
#include "communicator.hpp"

namespace fs = std::filesystem;

inline auto
get_random_vector(int N) {
    std::vector<int> vec(N);

    for (int i = 0; i < N; ++i) {
        vec[i] = i;
    }
    std::random_device rd;
    std::mt19937 g(rd());

    std::shuffle(vec.begin(), vec.end(), g);
    return vec;
}

void test_fs(long size_in_bytes, int m, bool do_read)
{
    auto& comm = mpi::Communicator::world();

    int num_ranks = comm.size();
    int rank = comm.rank();
    if (do_read) {
        auto vec = get_random_vector(num_ranks);
        rank = vec[rank];
    }

    int num_dirs = std::min(1000, num_ranks);

    int dir_id = rank % num_dirs;

    std::stringstream s;
    s << "dir" << dir_id;

    fs::path dir = s.str();

    comm.barrier();
    auto t0 = mpi::wtime();
    if (rank < num_dirs) {
        try {
            if (!fs::exists(dir)) {
                fs::create_directories(dir);
            }
        } catch (fs::filesystem_error const& e) {
            std::cout << "Filesystem error: " << e.what() << '\n';
        }
    }
    comm.barrier();
    auto t1 = mpi::wtime();

    int num_threads = omp_get_max_threads();

    // allocate memory
    std::vector<std::vector<char>> data(num_threads);
    for (int i = 0; i < num_threads; i++) {
        data[i] = std::vector<char>(size_in_bytes, 0);
    }

    comm.barrier();
    t1 = mpi::wtime();

    size_t num_files = num_ranks * num_threads * m;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();

        for (int i = 0; i < m; i++) {
            std::stringstream sf;
            sf << "file_r" << rank << "_t" << tid << "_i" << i << ".dat";
            fs::path file = dir / sf.str();

            try {
                if (do_read) {
                    std::ifstream ifs(file, std::ios::binary);
                    if (!ifs) {
                        throw std::runtime_error("Error opening file for reading.");
                    }
                    //ifs.seekg(0, std::ios::end);
                    //std::streamsize size = ifs.tellg();
                    //ifs.seekg(0, std::ios::beg);

                    if (!ifs.read(data[tid].data(), data[tid].size())) {
                        throw std::runtime_error("Error reading from file.");
                    }

                    ifs.close();

                } else { // write
                    std::fill(data[tid].begin(), data[tid].end(), (char)i);
                    std::ofstream ofs(file, std::ios::binary);
                    if (!ofs) {
                        throw std::runtime_error("Error opening file for writing.");
                    }
                    ofs.write(data[tid].data(), data[tid].size());
                    ofs.close();
                }
            } catch (const fs::filesystem_error& e) {
                std::cout << "Filesystem error: " << e.what() << '\n';
            }
        } // loop over local files
    }
    comm.barrier();
    auto t2 = mpi::wtime();

    auto t = t2 - t1;

    size_t total_size = size_in_bytes * num_files;

    auto num_ranks_per_node = mpi::num_ranks_per_node();

    if (comm.rank() == 0) {
        std::cout << " total number of MPI ranks : " << num_ranks << std::endl
                  << " number of nodes           : " << num_ranks / num_ranks_per_node + std::min(num_ranks % num_ranks_per_node, 1) << std::endl
                  << " ranks per node            : " << num_ranks_per_node << std::endl
                  << " threads per rank          : " << num_threads << std::endl;
        if (do_read) {
            std::cout << "-----------------------" << std::endl
                      << "|   test reading      |" << std::endl
                      << "-----------------------" << std::endl;
            std::cout << " total number of files       : " << num_files << std::endl
                      << " file read time              : " << t << " [s]" << std::endl
                      << " file read speed             : " << num_files / t << " [files/s] " << std::endl
                      << std::endl
                      << " total read volume           : " << total_size * 1e-9 << " [GiB]" << std::endl
                      << " total read speed            : " << total_size * 1e-9 / t << " [GiB/s]" << std::endl;
        } else {
            std::cout << "-----------------------" << std::endl
                      << "|   test writing      |" << std::endl
                      << "-----------------------" << std::endl;
            std::cout /*<< " total number of directories : " << num_dirs << std::endl
                      << " directory creation time     : " << t1 - t0 << " [s]" << std::endl
                      << " directory creation speed    : " << num_dirs / (t1 - t0) << " [dir/s]" << std::endl
                      << std::endl */
                      << " total number of files       : " << num_files << std::endl
                      << " file write time             : " << t << " [s]" << std::endl
                      << " file write speed            : " << num_files / t << " [files/s] " << std::endl
                      << std::endl
                      << " total written volume        : " << total_size * 1e-9 << " [GiB]" << std::endl
                      << " total write speed           : " << total_size * 1e-9 / t << " [GiB/s]" << std::endl;
        }
        std::cout << std::endl << std::flush;
    }
}

int main(int argn, char** argv)
{
    cmd_args args(argn, argv, {
        {"N=", "(long) file size (bytes)"},
        {"m=", "(int) local number of files"},
        {"repeat=", "(int) number of repetitions"},
        {"read", "read existing files"}
    });

    auto size_in_bytes = args.value<long>("N", 1000000);
    auto m = args.value<int>("m", 1);
    auto repeat = args.value<int>("repeat", 1);

    bool do_read = args.exist("read");

    mpi::Communicator::initialize(MPI_THREAD_SINGLE);

    for (int i = 0; i < repeat; i++) {
        test_fs(size_in_bytes, m, do_read);
    }

    mpi::Communicator::finalize();
    return 0;
}
