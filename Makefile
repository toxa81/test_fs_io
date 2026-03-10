all:
	mpic++ -O3 -fopenmp cmd_args.cpp  communicator.cpp  test_fs_io.cpp -o test_fs_io

