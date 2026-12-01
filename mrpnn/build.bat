@echo off
rem Builds the MRPNN benchmark harness with CUDA 11.8 + MSVC 2019 (their code uses texture references,
rem removed in CUDA 12). Compiled for sm_86 with compute_86 PTX embedded; the driver JIT-compiles the PTX
rem for newer GPUs (RTX 5090 = sm_120) on first launch.
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
set UP=%~dp0upstream\core
cd /d %~dp0
"%CUDA%\bin\nvcc.exe" -O3 -rdc=true -use_fast_math -maxrregcount=168 ^
  -gencode arch=compute_86,code=[sm_86,compute_86] -std=c++17 -D_HAS_STD_BYTE=0 ^
  -Xcompiler "/openmp /Ot /EHsc" -I"%UP%" ^
  bench_mrpnn.cu "%UP%\vector.cu" "%UP%\renderResources.cu" "%UP%\radiancePredict.cu" "%UP%\omp.cpp" ^
  -o bench_mrpnn.exe
