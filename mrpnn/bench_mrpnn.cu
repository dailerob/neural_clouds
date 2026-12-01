// Benchmark harness for MRPNN (Hu et al., SIGGRAPH 2023, github.com/What-a-stupid-username/MRPNN).
// It compiles together with MRPNN's GPL-3.0 sources, so this file is licensed under the GNU GPL v3.0
// (LICENSES/GPL-3.0.txt), not the MIT licence of the rest of the repository.
// SPDX-License-Identifier: GPL-3.0
//
// Renders our camera rays through their renderer, unchanged: it #includes their volume.cu so this file
// can reach the renderer's device globals (random seed per frame) without editing upstream code.
//
// bench_mrpnn <volume.raw> <rays.bin> <W> <H> <Lx> <Ly> <Lz> <alpha> <g> <albedo> <spp> <mode> <out.bin> [multiScatter]
//   volume.raw : 512^3 float32, index [x][y][z] (z fastest), unit box [-0.5, 0.5]^3, extinction = alpha * value
//   rays.bin   : W*H*6 float32 (origin xyz, direction xyz) in the same unit box coordinates
//   mode       : mrpnn | pt   (pt = their reference path tracer, used to check the unit mapping)
//   out.bin    : W*H*3 float32, mean over spp frames (black environment: sun only)
// Prints timing lines "TIME ..." for the parser.
#include "volume.cu"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// texel centres of their phase table (_HGLut, bound by UpdateHGLut): row = angle, column = cosine
__global__ void ReadLut(float* out)
{
    int i = threadIdx.x, j = blockIdx.x;
    out[j * LUT_SIZE + i] = tex2D<float>(_HGLut, (i + 0.5f) / LUT_SIZE, (j + 0.5f) / LUT_SIZE);
}

__global__ void BenchKernel(float3* acc, const float3* ori, const float3* dir, int W, int H,
                            float3 L, float alpha, float g, int mode, int multi)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    bool valid = x < W && y < H;
    int idx = valid ? y * W + x : 0;
    float4 r;
    if (mode == 0)
        r = NNPredict<Type::MRPNN>(ori[idx], dir[idx], L, float3{ 1, 1, 1 }, alpha, g);
    else
        r = CalculateRadiance(ori[idx], dir[idx], L, float3{ 1, 1, 1 }, alpha, multi, g, 1);
    if (valid) {
        float3 c = make_float3(r);
        acc[idx] = acc[idx] + c;
    }
}

int main(int argc, char** argv)
{
    if (argc == 4 && strcmp(argv[1], "lut") == 0) {    // bench_mrpnn lut <g> <out.bin>: their 512x512 HG table
        VolumeRender v(512);
        v.UpdateHGLut((float)atof(argv[2])); cudaDeviceSynchronize();
        std::vector<float> lut(LUT_SIZE * LUT_SIZE);
        float* d_lut; cudaMalloc(&d_lut, sizeof(float) * LUT_SIZE * LUT_SIZE);
        ReadLut<<<LUT_SIZE, LUT_SIZE>>>(d_lut);
        cudaMemcpy(lut.data(), d_lut, sizeof(float) * LUT_SIZE * LUT_SIZE, cudaMemcpyDeviceToHost);
        FILE* f = fopen(argv[3], "wb"); fwrite(lut.data(), sizeof(float), lut.size(), f); fclose(f);
        printf("done\n"); return 0;
    }
    if (argc < 14) { printf("usage: see header\n"); return 1; }
    const char* volPath = argv[1]; const char* rayPath = argv[2];
    int W = atoi(argv[3]), H = atoi(argv[4]);
    float3 L = normalize(float3{ (float)atof(argv[5]), (float)atof(argv[6]), (float)atof(argv[7]) });
    float alpha = atof(argv[8]), g = atof(argv[9]), albedo = atof(argv[10]);
    int spp = atoi(argv[11]);
    int mode = strcmp(argv[12], "pt") == 0 ? 1 : 0;
    const char* outPath = argv[13];
    int multi = argc > 14 ? atoi(argv[14]) : 512;
    const int R = 512;

    // black 1x1 environment, so escaping paths and missed rays add nothing (sun-only comparison)
    {
        cudaChannelFormatDesc d = cudaCreateChannelDesc<float4>();
        cudaArray* a; cudaMallocArray(&a, &d, 1, 1);
        float4 z = { 0, 0, 0, 0 };
        cudaMemcpy2DToArray(a, 0, 0, &z, sizeof(float4), sizeof(float4), 1, cudaMemcpyHostToDevice);
        cudaBindTextureToArray(_HDRI, a, d);
    }

    VolumeRender v(R);
    {
        FILE* f = fopen(volPath, "rb");
        if (!f) { printf("no volume\n"); return 1; }
        std::vector<float> buf((size_t)R * R * R);
        fread(buf.data(), sizeof(float), buf.size(), f); fclose(f);
        for (int x = 0; x < R; x++) for (int y = 0; y < R; y++) for (int z = 0; z < R; z++)
            v.SetData(x, y, z, buf[((size_t)x * R + y) * R + z]);
    }
    {   // density mips etc. (CPU in their code): redone whenever the cloud shape changes
        auto t0 = std::chrono::high_resolution_clock::now();
        v.Update(); cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        printf("TIME volume_update_ms %.1f\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    v.SetScatterRate(float3{ albedo, albedo, albedo });

    std::vector<float> rays((size_t)W * H * 6);
    { FILE* f = fopen(rayPath, "rb"); fread(rays.data(), sizeof(float), rays.size(), f); fclose(f); }
    std::vector<float3> o(W * H), dd(W * H);
    for (int i = 0; i < W * H; i++) {
        o[i] = float3{ rays[i * 6], rays[i * 6 + 1], rays[i * 6 + 2] };
        dd[i] = float3{ rays[i * 6 + 3], rays[i * 6 + 4], rays[i * 6 + 5] };
    }
    float3 *d_o, *d_d, *d_acc;
    cudaMalloc(&d_o, sizeof(float3) * W * H); cudaMalloc(&d_d, sizeof(float3) * W * H);
    cudaMalloc(&d_acc, sizeof(float3) * W * H);
    cudaMemcpy(d_o, o.data(), sizeof(float3) * W * H, cudaMemcpyHostToDevice);
    cudaMemcpy(d_d, dd.data(), sizeof(float3) * W * H, cudaMemcpyHostToDevice);
    cudaMemset(d_acc, 0, sizeof(float3) * W * H);

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float ms;
    // per-light precompute: phase LUT + transmittance mips toward the light (redone whenever the sun moves)
    if (mode == 0) {
        v.UpdateHGLut(g); v.Update_TR(L, alpha); cudaDeviceSynchronize();       // warm-up / JIT
        for (int k = 0; k < 2; k++) {
            float3 L2 = normalize(L + float3{ 1e-4f * (k + 1), 0, 0 });
            cudaEventRecord(e0); v.Update_TR(L2, alpha); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            printf("TIME update_tr_ms %.3f\n", ms);
        }
        v.Update_TR(L, alpha);
        cudaDeviceSynchronize();
    }
    CheckError;

    dim3 blk(8, 4), grd((W + 7) / 8, (H + 3) / 4);
    double total = 0; int timed = 0;
    for (int i = 0; i < spp; i++) {
        cudaMemcpyToSymbol(frameNum, &i, sizeof(int));
        int rn = i * 7919 + 13;
        cudaMemcpyToSymbol(randNum, &rn, sizeof(int));
        cudaEventRecord(e0);
        BenchKernel<<<grd, blk>>>(d_acc, d_o, d_d, W, H, L, alpha, g, mode, multi);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1);
        if (i == 0) printf("TIME first_frame_ms %.3f\n", ms);
        else { total += ms; timed++; }
        if (i == 0 || (i + 1) % 64 == 0) { printf("frame %d %.3f ms\n", i + 1, ms); fflush(stdout); }
    }
    CheckError;
    if (timed) printf("TIME frame_ms %.4f\n", total / timed);

    std::vector<float3> acc(W * H);
    cudaMemcpy(acc.data(), d_acc, sizeof(float3) * W * H, cudaMemcpyDeviceToHost);
    std::vector<float> outv((size_t)W * H * 3);
    for (int i = 0; i < W * H; i++) {
        outv[i * 3] = acc[i].x / spp; outv[i * 3 + 1] = acc[i].y / spp; outv[i * 3 + 2] = acc[i].z / spp;
    }
    FILE* f = fopen(outPath, "wb"); fwrite(outv.data(), sizeof(float), outv.size(), f); fclose(f);
    printf("done\n");
    return 0;
}
