# Patches Directory

| Model Line | Waves | How to Build |
|---|---|---|
| **Qwen4-35B-A3B** *(Flagship)* | **Waves 1–19** | Clone the pre-patched fork [**`coutinhomarco/llama.cpp-rdna3`**](https://github.com/coutinhomarco/llama.cpp-rdna3) (`rdna3-opt` branch / `v19-rdna3` tag), or run [`scripts/build-qwen4.sh`](../scripts/build-qwen4.sh). Incremental per-wave `.patch` files are also archived in `outputs/wave14-*/` through `outputs/wave19-*/`. |
| **Qwen3.8-27B** | **Waves 1–10** | Apply [`rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch`](rdna3-gfx1100-waves1-10-over-upstream-e6d624b9a.patch) over upstream `llama.cpp` commit `e6d624b9a4b95c6b52f5ca384d70b75581f9821a`, or run [`scripts/build.sh`](../scripts/build.sh). |
| **Inkling-2-Mini** | **Wave 9** | Apply [`outputs/inkling2-mini/waves1-9-over-441d04598.patch`](../outputs/inkling2-mini/waves1-9-over-441d04598.patch) over upstream `441d04598`. |
