# Build the Assignment 4 programs. Same flags as Assignments 1-3.
#   build/matmul3      seq / par (OpenMP) of Assignment 3, unchanged source
#   build/matmul4_mpi  distributed version (MPI, MPICH from the Python venv: pip install mpich;
#                      gcc is called directly because mpicc breaks on paths with spaces)
CC     := gcc
MPI    := .venv
MPIEXEC:= .venv/bin/mpiexec
CFLAGS := -O2 -std=c17 -Wall -Wextra -ffp-contract=off

.PHONY: all test clean
all: build/matmul3 build/matmul4_mpi

build/matmul3: c/matmul3.c | build
	$(CC) $(CFLAGS) -fopenmp -o $@ $<

build/matmul4_mpi: c/matmul4_mpi.c | build
	$(CC) $(CFLAGS) -I$(MPI)/include -o $@ $< -L$(MPI)/lib -Wl,-rpath,'$$ORIGIN/../$(MPI)/lib' -lmpi

build:
	mkdir -p build

test: all
	./build/matmul3 --selftest | tail -1
	for P in 1 2 3 4 5 8 12; do $(MPIEXEC) -n $$P ./build/matmul4_mpi --selftest | tail -1; done

clean:
	rm -rf build
