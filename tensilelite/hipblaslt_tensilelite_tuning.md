## Demo 1: hipBLASLt Tensilelite Tuning

### Step 1: Setup Enviroment
docker pull rocm/dev-ubuntu-22.04:7.2-complete

### Build hipBLASLt and Tensilelite Client
```bash
export LD_LIBRARY_PATH=/opt/rocm/llvm/lib/:$LD_LIBRARY_PATH
git clone https://github.com/ROCm/rocm-libraries.git -b develop
cd ~/rocm-libraries/projects/hipblaslt/tensilelite/ 
pip install "cmake<4" && pip install -r requirements-dev.txt
sudo apt install libboost-filesystem-dev libboost-program-options-dev -y
pip install invoke && invoke build-client && cd ..
./install.sh -cd -a gfx942
```

### Step 2: Run benchmark and check **solutionIndex**, **kernel/solution_name**, **us**, **norms**, **batched_norm**
- HIPBLASLT_LOG_FILE=hblt_example.yaml HIPBLASLT_LOG_MASK=128/64 python run_model.py
- Run benchmark
```bash
~/rocm-libraries/projects/hipblaslt/build/release/clients/hipblaslt-bench --yaml hblt_example.yaml --device 0
```

### Step 3: Prepare tuning process
Update `tuning_config.yaml` in BenchmarkProblems section

### Step 4: Run tuning process
```bash
HIP_FORCE_DEV_KERNARG=1 ~/rocm-libraries/projects/hipblaslt/tensilelite/Tensile/bin/Tensile tuning_config.yaml tensile_tuning_result
```

### Step 5: Create Tensile library for verification
```bash
~/rocm-libraries/projects/hipblaslt/tensilelite/Tensile/bin/TensileCreateLibrary \
--code-object-version=5 --cxx-compiler=amdclang++ --library-format=msgpack \
--architecture=gfx942 tensile_tuning_result/3_LibraryLogic/ tensile HIP
```

bullt solution will be saved in `tensile` directory

### Step 6: Verify performance and accuracy of tuned solution
### Run benchmark test with reference solution
```bash
~/rocm-libraries/projects/hipblaslt/build/release/clients/hipblaslt-bench --yaml hblt_example.yaml --device 0
```
### Run benchmark test with tuned solution
```bash
HIPBLASLT_TENSILE_LIBPATH=tensile/library ~/rocm-libraries/projects/hipblaslt/build/release/clients/hipblaslt-bench  --yaml hblt_example.yaml --device 0
```

### Step 7: Merge tuned solution into existing solutions
Pre-check:
- If tuned solution reach more than 3-5% uplift compared to reference solution
- If tuned solution pass the norm check via add `--verify` option in hipblaslt-bench

```bash
~/rocm-libraries/projects/hipblaslt/tensilelite/Tensile/bin/TensileMergeLibrary --no_eff --force_merge=True \
~/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/aquavanjaram/gfx942_80cu/Equality/ \
tensile_tuning_result/3_LibraryLogic/ \
~/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/aquavanjaram/gfx942_80cu/Equality/
```

### Step 8: Rebuild hipBLASLt and install in /opt/rocm
```bash
./install.sh -i -a gfx942
```