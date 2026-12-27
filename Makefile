# make -j : one object per precision_order_mode, so the build parallelises
# double is only a slow reference for testing. float stops at order 16: order N needs 1/(2N)!, which
# float32 cannot represent at N=20
ORDERS := 4 6 8 10 12 16
NVCC ?= nvcc
FLAGS := -std=c++20 -O3 -Xcompiler -fPIC -arch=native
# log-PDE tiles, order_dimension; other dimensions are padded up to the next one listed
LOGPDE := $(foreach n,4 8,$(foreach d,2 3 4 6 8,build/logpde_$(n)_$(d).o))
OBJ := $(foreach m,0 1 2,$(ORDERS:%=build/float_%_$(m).o)) build/double_20_0.o build/products.o $(LOGPDE)
sigkern/libgoursat.so: $(OBJ)
	$(NVCC) -shared -o $@ $^
build/products.o: sigkern/csrc/products.cu
	@mkdir -p build
	$(NVCC) $(FLAGS) -c $< -o $@
build/logpde_%.o: sigkern/csrc/logpde.cu
	@mkdir -p build
	$(NVCC) $(FLAGS) -DORD=$(word 1,$(subst _, ,$*)) -DDIM=$(word 2,$(subst _, ,$*)) -c $< -o $@
build/%.o: sigkern/csrc/goursat.cu
	@mkdir -p build
	$(NVCC) $(FLAGS) -DREAL=$(word 1,$(subst _, ,$*)) -DORD=$(word 2,$(subst _, ,$*)) -DMODE=$(word 3,$(subst _, ,$*)) -c $< -o $@
