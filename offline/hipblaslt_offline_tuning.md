## Demo 2: hipBLASLt Offline Tuning

### Step 1: Collect hipBLASlt log from model inference
```bash
HIPBLASLT_LOG_MASK=32 HIPBLASLT_LOG_FILE=Qwen3-32B_hipblaslt.log python3 run_model.py
```

### Step 2: Run GEMM offline tuning
```bash
export PATH=$PATH:$HOME/rocm-libraries/projects/hipblaslt/build/release/clients
cd ~/rocm-libraries/projects/hipblaslt/utilities/QuickTune
nohup python3 gemm_tuning.py --input_file example/Qwen3-32B_hipblaslt.log --output_path offline_tuning_result --requested_solution 128 --swizzleA > output.log 2>&1 
```

### Step 3: Analysis GEMM tuning result
```bash
python3 tuning_analysis.py --input_log offline_tuning_result/unique_Qwen3-32B_hipblaslt.log --input_csv offline_tuning_result/tuning_result.csv --output_csv offline_tuning_result/analysis.csv
```
```bash
Total -m -n -k combos: 13

                  (-m, -n, -k)   count  baseline/tuned  total_baseline(us)   total_tuned(us)   baseline%    tuned%
------------------------------------------------------------------------------------------------------------------
            (6400, 4000, 5120)       1       109.22%            1397.890          1279.890       45.42%     48.95%
            (5120, 4000, 3200)       1       123.99%             789.434           636.687       25.65%     24.35%
            (5120, 4000, 1024)       1       131.57%             312.454           237.489       10.15%      9.08%
            (1280, 4000, 5120)       1       105.82%             284.756           269.085        9.25%     10.29%
              (18992, 1, 5120)       1       149.51%              88.168            58.970        2.86%      2.26%
               (6400, 8, 5120)       1       165.01%              43.779            26.531        1.42%      1.01%
               (6400, 1, 5120)       1       167.09%              43.478            26.021        1.41%      1.00%
               (5120, 1, 3200)       1       131.99%              22.955            17.392        0.75%      0.67%
               (5120, 8, 3200)       1       123.52%              22.308            18.061        0.72%      0.69%
               (1280, 8, 5120)       1       179.64%              20.518            11.422        0.67%      0.44%
               (1280, 1, 5120)       1       177.26%              20.318            11.462        0.66%      0.44%
               (5120, 8, 1024)       1       144.38%              15.889            11.005        0.52%      0.42%
               (5120, 1, 1024)       1       142.65%              15.587            10.927        0.51%      0.42%
------------------------------------------------------------------------------------------------------------------
Gemm Speedup: 1.18x
Total baseline time: 3077.534 us, Total tuned time: 2614.941 us

Output CSV: offline_tuning_result/analysis.csv
```

### Step 4: Adopt tuned solution
Please note: tuned gemm kernel solutions with `--swizzleA --transA T --transB N` option, therefore, model weights need to be transposed (preshuffled) after loading to invoke the tuned gemm kernel correctly.
```bash
unset HIPBLASLT_TUNING_FILE
export HIPBLASLT_TUNING_OVERRIDE_FILE=offline_tuning_result/tuning.txt
python3 run_model.py
```

Reference:
- https://rocm.blogs.amd.com/artificial-intelligence/hipblaslt_offline_tuning/README.html
