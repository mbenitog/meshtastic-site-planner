/* GPU runner for the ultra DSM path (OpenCL).  Same interface and output as
 * the CPU runner (engine/native/ultra_main.cpp, see ultra_common.h).
 *
 * The surface stays on the device for the life of the process and the kernel
 * walks it directly (see the streaming section of itm_kernel.cl), so there is
 * no per-cell profile buffer and no VRAM budget to tune: a process needs the
 * surface plus one tile of output. */

#include "../native/ultra_common.h"

#include <chrono>

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

/* ---- OpenCL error helper ---- */

static const char *cl_err(cl_int e) {
    switch (e) {
    case CL_SUCCESS: return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND: return "CL_DEVICE_NOT_FOUND";
    case CL_INVALID_PLATFORM: return "CL_INVALID_PLATFORM";
    case CL_INVALID_DEVICE: return "CL_INVALID_DEVICE";
    case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
    case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
    case CL_INVALID_PROGRAM: return "CL_INVALID_PROGRAM";
    case CL_INVALID_PROGRAM_EXECUTABLE: return "CL_INVALID_PROGRAM_EXECUTABLE";
    case CL_INVALID_KERNEL: return "CL_INVALID_KERNEL";
    case CL_INVALID_KERNEL_ARGS: return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_WORK_GROUP_SIZE: return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
    case CL_BUILD_PROGRAM_FAILURE: return "CL_BUILD_PROGRAM_FAILURE";
    case CL_COMPILER_NOT_AVAILABLE: return "CL_COMPILER_NOT_AVAILABLE";
    case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_MAP_FAILURE: return "CL_MAP_FAILURE";
    default: return "<unknown>";
    }
}
#define CL_CHECK(expr) do { cl_int _e = (expr); if (_e != CL_SUCCESS) { \
    fprintf(stderr, "OpenCL error %s at %s:%d\n", cl_err(_e), __FILE__, __LINE__); \
    exit(1); } } while (0)

/* ---- device selection ---- */

static int dev_has_ext(cl_device_id d, const char *name) {
    char buf[16384]; size_t n = 0;
    if (clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, sizeof(buf), buf, &n) != CL_SUCCESS) return 0;
    buf[n < sizeof(buf) ? n : sizeof(buf) - 1] = '\0';
    for (char *p = buf; *p; ) {
        char *e = p; while (*e && *e != ' ') e++;
        char sv = *e; *e = '\0';
        if (strcmp(p, name) == 0) { *e = sv; return 1; }
        *e = sv; p = (*e == '\0') ? e : e + 1;
    }
    return 0;
}

struct DevicePick {
    cl_platform_id platform;
    cl_device_id   device;
    cl_bool        has_fp64;
    cl_device_type type;
    char           name[256];
    cl_uint        compute_units;
};

static int pick_device(int forced_plat, int forced_dev, DevicePick *out) {
    cl_uint nplat = 0;
    if (clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) {
        fprintf(stderr, "opencl: no platforms found\n"); return 1;
    }
    std::vector<cl_platform_id> plats(nplat);
    clGetPlatformIDs(nplat, plats.data(), NULL);

    DevicePick best; bool have_best = false; int best_score = -1;
    for (cl_uint pi = 0; pi < nplat; pi++) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0)
            continue;
        std::vector<cl_device_id> devs(ndev);
        clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, ndev, devs.data(), NULL);
        for (cl_uint di = 0; di < ndev; di++) {
            if (forced_plat >= 0 && (int)pi != forced_plat) continue;
            if (forced_dev >= 0 && (int)di != forced_dev) continue;
            DevicePick c;
            c.platform = plats[pi]; c.device = devs[di];
            cl_device_type t = 0;
            clGetDeviceInfo(devs[di], CL_DEVICE_TYPE, sizeof(t), &t, NULL);
            c.type = t;
            c.has_fp64 = dev_has_ext(devs[di], "cl_khr_fp64") ? CL_TRUE : CL_FALSE;
            clGetDeviceInfo(devs[di], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(c.compute_units), &c.compute_units, NULL);
            size_t nl = 0;
            clGetDeviceInfo(devs[di], CL_DEVICE_NAME, sizeof(c.name), c.name, &nl);
            c.name[nl < sizeof(c.name) ? nl : sizeof(c.name)-1] = '\0';
            int score = 0;
            if (t == CL_DEVICE_TYPE_GPU) score += 100;
            if (c.has_fp64) score += 10;
            score += (int)c.compute_units;
            if (!have_best || score > best_score) { best = c; best_score = score; have_best = true; }
        }
    }
    if (!have_best) { fprintf(stderr, "opencl: no matching device\n"); return 1; }
    *out = best;
    return 0;
}

static int probe_devices(int forced_plat, int forced_dev) {
        cl_uint nplat = 0;
        if (clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) {
            printf("{\"status\":\"error\",\"message\":\"no OpenCL platforms found\"}\n");
            return 1;
        }
        std::vector<cl_platform_id> plats(nplat);
        clGetPlatformIDs(nplat, plats.data(), NULL);

        struct DevInfo {
            int platform_idx;
            int device_idx;
            char name[256];
            const char *type_str;
            cl_uint compute_units;
            bool has_fp64;
            cl_ulong gmem;
            cl_ulong max_alloc;
            int score;
        };
        std::vector<DevInfo> found_devs;
        int best_idx = -1;
        int best_score = -1;

        for (cl_uint pi = 0; pi < nplat; pi++) {
            cl_uint ndev = 0;
            if (clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0)
                continue;
            std::vector<cl_device_id> devs(ndev);
            clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, ndev, devs.data(), NULL);
            for (cl_uint di = 0; di < ndev; di++) {
                if (forced_plat >= 0 && (int)pi != forced_plat) continue;
                if (forced_dev >= 0 && (int)di != forced_dev) continue;

                DevInfo d;
                d.platform_idx = (int)pi;
                d.device_idx = (int)di;
                cl_device_type t = 0;
                clGetDeviceInfo(devs[di], CL_DEVICE_TYPE, sizeof(t), &t, NULL);
                d.type_str = (t == CL_DEVICE_TYPE_GPU) ? "GPU" : ((t == CL_DEVICE_TYPE_CPU) ? "CPU" : "ACCELERATOR");
                d.has_fp64 = dev_has_ext(devs[di], "cl_khr_fp64") ? true : false;
                clGetDeviceInfo(devs[di], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(d.compute_units), &d.compute_units, NULL);
                size_t nl = 0;
                clGetDeviceInfo(devs[di], CL_DEVICE_NAME, sizeof(d.name), d.name, &nl);
                d.name[nl < sizeof(d.name) ? nl : sizeof(d.name) - 1] = '\0';
                clGetDeviceInfo(devs[di], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(d.gmem), &d.gmem, NULL);
                clGetDeviceInfo(devs[di], CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(d.max_alloc), &d.max_alloc, NULL);

                int score = 0;
                if (t == CL_DEVICE_TYPE_GPU) score += 100;
                if (d.has_fp64) score += 10;
                score += (int)d.compute_units;
                d.score = score;

                if (best_idx < 0 || score > best_score) {
                    best_score = score;
                    best_idx = (int)found_devs.size();
                }
                found_devs.push_back(d);
            }
        }

        if (found_devs.empty()) {
            printf("{\"status\":\"error\",\"message\":\"no matching OpenCL devices found\"}\n");
            return 1;
        }

        printf("{\"status\":\"ok\",\"devices\":[");
        for (size_t i = 0; i < found_devs.size(); i++) {
            const auto &d = found_devs[i];
            printf("{\"platform\":%d,\"device\":%d,\"name\":\"%s\",\"type\":\"%s\",\"compute_units\":%u,\"has_fp64\":%s,\"vram_bytes\":%llu,\"vram_mb\":%llu,\"max_alloc_mb\":%llu}%s",
                   d.platform_idx, d.device_idx, d.name, d.type_str, d.compute_units,
                   d.has_fp64 ? "true" : "false",
                   (unsigned long long)d.gmem,
                   (unsigned long long)(d.gmem / (1024 * 1024)),
                   (unsigned long long)(d.max_alloc / (1024 * 1024)),
                   (i + 1 < found_devs.size()) ? "," : "");
        }
        const auto &best = found_devs[best_idx];
        printf("],\"platform\":%d,\"device_index\":%d,\"device\":\"%s\",\"type\":\"%s\",\"compute_units\":%u,\"has_fp64\":%s,\"vram_bytes\":%llu,\"vram_mb\":%llu,\"max_alloc_mb\":%llu}\n",
               best.platform_idx, best.device_idx, best.name, best.type_str, best.compute_units,
               best.has_fp64 ? "true" : "false",
               (unsigned long long)best.gmem,
               (unsigned long long)(best.gmem / (1024 * 1024)),
               (unsigned long long)(best.max_alloc / (1024 * 1024)));
        return 0;
}

/* ---- program build with an on-disk binary cache ---- */

static std::string read_file(const std::string &path) {
    std::string out;
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return out;
    char buf[65536];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), fp)) > 0;) out.append(buf, n);
    fclose(fp);
    return out;
}

/* FNV-1a.  The key covers kernel source, options, device and driver, so an
 * updated kernel or driver can never pick up a stale binary. */
static std::string cache_path(const DevicePick &pick, const std::string &src, const char *opts) {
    char driver[256] = "";
    clGetDeviceInfo(pick.device, CL_DRIVER_VERSION, sizeof(driver) - 1, driver, NULL);
    std::string key = src + '\0' + opts + '\0' + pick.name + '\0' + driver;
    unsigned long long h = 1469598103934665603ULL;
    for (unsigned char c : key) { h ^= c; h *= 1099511628211ULL; }
    const char *dir = getenv("ULTRA_CL_CACHE_DIR");
    if (!dir || !*dir) return "";
    char name[64];
    snprintf(name, sizeof(name), "/itm_%016llx.bin", h);
    return std::string(dir) + name;
}

static cl_program build_program(cl_context ctx, const DevicePick &pick, const char *kernel_path,
                                const char *opts) {
    std::string src = read_file(kernel_path);
    if (src.empty()) { fprintf(stderr, "cannot read kernel %s\n", kernel_path); return NULL; }
    std::string bin_path = cache_path(pick, src, opts);
    cl_int e;
    if (!bin_path.empty()) {
        std::string bin = read_file(bin_path);
        if (!bin.empty()) {
            size_t n = bin.size();
            const unsigned char *b = (const unsigned char *)bin.data();
            cl_int status = CL_SUCCESS;
            cl_program prog = clCreateProgramWithBinary(ctx, 1, &pick.device, &n, &b, &status, &e);
            if (e == CL_SUCCESS && status == CL_SUCCESS &&
                clBuildProgram(prog, 1, &pick.device, opts, NULL, NULL) == CL_SUCCESS)
                return prog;
            if (prog) clReleaseProgram(prog);
        }
    }
    const char *s = src.c_str();
    size_t len = src.size();
    cl_program prog = clCreateProgramWithSource(ctx, 1, &s, &len, &e);
    CL_CHECK(e);
    e = clBuildProgram(prog, 1, &pick.device, opts, NULL, NULL);
    if (e != CL_SUCCESS) {
        size_t n = 0;
        clGetProgramBuildInfo(prog, pick.device, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
        std::string log(n, '\0');
        clGetProgramBuildInfo(prog, pick.device, CL_PROGRAM_BUILD_LOG, n, &log[0], NULL);
        fprintf(stderr, "kernel build failed: %s\n%s\n", cl_err(e), log.c_str());
        return NULL;
    }
    size_t n = 0;
    if (!bin_path.empty() &&
        clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(n), &n, NULL) == CL_SUCCESS && n) {
        std::string bin(n, '\0');
        unsigned char *b = (unsigned char *)&bin[0];
        if (clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(b), &b, NULL) == CL_SUCCESS) {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), ".%d.tmp", (int)getpid());
            FILE *fp = fopen((bin_path + tmp).c_str(), "wb");
            if (fp) {
                bool ok = fwrite(bin.data(), 1, n, fp) == n;
                ok = fclose(fp) == 0 && ok;
                if (ok) rename((bin_path + tmp).c_str(), bin_path.c_str());
                else unlink((bin_path + tmp).c_str());
            }
        }
    }
    return prog;
}

/* qerfi from itm_kernel.cl: standard normal deviate of (1 - q) */
static double qerfi(double q) {
    double x = 0.5 - q;
    double t = std::max(0.5 - fabs(x), 0.000001);
    t = sqrt(-2.0 * log(t));
    double v = t - ((0.010328 * t + 0.802853) * t + 2.515516698) /
                       (((0.001308 * t + 0.189269) * t + 1.432788) * t + 1.0);
    return x < 0.0 ? -v : v;
}

/* --scatter: see scatter.cl and backend/ultra/scatter.py. Grids are raw float32
 * files, and the result one more of the same size as --ground. */
static int run_scatter(int argc, char **argv, const DevicePick &pick) {
    bool ok = true;
    int w = (int)arg_req(argc, argv, "--width", &ok), h = (int)arg_req(argc, argv, "--height", &ok);
    int per = (int)arg_req(argc, argv, "--per", &ok);
    const char *names[4] = {"--ground", "--direct", "--patches", "--kernel"};
    std::string in[4];
    for (int i = 0; i < 4; i++) {
        const char *path = arg_s(argc, argv, names[i]);
        in[i] = !path ? "" : i < 3 ? read_file(path) : path;
        if (in[i].empty()) { fprintf(stderr, "cannot read %s\n", names[i]); return 2; }
    }
    const char *out_path = arg_s(argc, argv, "--out");
    size_t bytes = (size_t)w * h * 4;
    if (!ok || !out_path || w <= 0 || h <= 0 || per <= 0) return 2;
    int pw = (w + per - 1) / per, ph = (h + per - 1) / per;
    if (in[0].size() != bytes || in[1].size() != bytes || in[2].size() != (size_t)pw * ph * 16) {
        fprintf(stderr, "grids of the wrong size\n");
        return 2;
    }
    cl_int e;
    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)pick.platform, 0};
    cl_context ctx = clCreateContext(props, 1, &pick.device, NULL, NULL, &e);
    CL_CHECK(e);
    cl_command_queue q = clCreateCommandQueue(ctx, pick.device, 0, &e);
    CL_CHECK(e);
    cl_program prog = build_program(ctx, pick, in[3].c_str(), "");
    if (!prog) return 1;
    cl_kernel k = clCreateKernel(prog, "scatter", &e);
    CL_CHECK(e);
    cl_mem m[3], d_out;
    for (int i = 0; i < 3; i++) {
        m[i] = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, in[i].size(), &in[i][0], &e);
        CL_CHECK(e);
    }
    d_out = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, NULL, &e);
    CL_CHECK(e);
    cl_uint a = 0;
    auto arg = [&](size_t size, const void *v) { CL_CHECK(clSetKernelArg(k, a++, size, v)); };
    auto arg_i = [&](int v) { arg(sizeof(v), &v); };
    arg(sizeof(cl_mem), &m[0]); arg(sizeof(cl_mem), &m[1]); arg_i(w); arg_i(h);
    arg(sizeof(cl_mem), &m[2]); arg_i(pw); arg_i(ph); arg_i(per);
    for (const char *name : {"--cell-m", "--rx-height-m", "--wavelength-m", "--curvature", "--reach-m", "--floor-mw"}) {
        float v = (float)arg_req(argc, argv, name, &ok);
        arg(sizeof(v), &v);
    }
    if (!ok) return 2;
    cl_uint row_arg = a++;
    arg(sizeof(d_out), &d_out);
    /* In slices of about 0.1 s, like the tiles. */
    for (int r = 0, rows = 4; r < h;) {
        int slice = std::min(rows, h - r);
        size_t global[2] = {(size_t)w, (size_t)slice};
        CL_CHECK(clSetKernelArg(k, row_arg, sizeof(int), &r));
        auto t0 = std::chrono::steady_clock::now();
        CL_CHECK(clEnqueueNDRangeKernel(q, k, 2, NULL, global, NULL, 0, NULL, NULL));
        CL_CHECK(clFinish(q));
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        r += slice;
        rows = std::max(1, (int)(slice * std::max(0.5, std::min(4.0, 0.1 / std::max(dt, 1e-4)))));
    }
    std::vector<float> out((size_t)w * h);
    CL_CHECK(clEnqueueReadBuffer(q, d_out, CL_TRUE, 0, bytes, out.data(), 0, NULL, NULL));
    return ultra_write(out_path, out.data(), bytes) ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *env_plat = getenv("ULTRA_OPENCL_PLATFORM"), *env_dev = getenv("ULTRA_OPENCL_DEVICE");
    int forced_plat = (int)arg_f(argc, argv, "--platform", env_plat ? atoi(env_plat) : -1);
    int forced_dev = (int)arg_f(argc, argv, "--device", env_dev ? atoi(env_dev) : -1);
    if (arg_flag(argc, argv, "--probe")) return probe_devices(forced_plat, forced_dev);
    if (arg_flag(argc, argv, "--scatter")) {
        DevicePick pick;
        if (pick_device(forced_plat, forced_dev, &pick) != 0) return 1;
        return run_scatter(argc, argv, pick);
    }

    UltraParams params;
    if (!ultra_parse(argc, argv, &params)) return 2;
    const int16_t *surface = ultra_map_surface(params);
    if (!surface) return 1;
    const char *kernel_path = arg_s(argc, argv, "--kernel");
    if (!kernel_path) kernel_path = "engine/opencl/itm_kernel.cl";

    DevicePick pick;
    if (pick_device(forced_plat, forced_dev, &pick) != 0) return 1;
    const char *prec = getenv("ULTRA_PRECISION");
    bool fp64 = pick.has_fp64 && !arg_flag(argc, argv, "--fp32") && !(prec && strcasecmp(prec, "fp32") == 0);

    cl_int e;
    cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)pick.platform, 0};
    cl_context ctx = clCreateContext(props, 1, &pick.device, NULL, NULL, &e);
    CL_CHECK(e);
    cl_command_queue q = clCreateCommandQueue(ctx, pick.device, 0, &e);
    CL_CHECK(e);
    cl_program prog = build_program(ctx, pick, kernel_path, fp64 ? "-DUSE_DOUBLE" : "");
    if (!prog) return 1;
    cl_kernel kern = clCreateKernel(prog, "itm_stream_kernel", &e);
    CL_CHECK(e);
    cl_kernel build_near = clCreateKernel(prog, "build_near", &e);
    CL_CHECK(e);
    cl_kernel build_far = clCreateKernel(prog, "build_far", &e);
    CL_CHECK(e);

    cl_ulong global_mem = 0, max_alloc = 0;
    clGetDeviceInfo(pick.device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem), &global_mem, NULL);
    clGetDeviceInfo(pick.device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL);
    size_t surf_bytes = (size_t)params.width * (size_t)params.height * sizeof(int16_t);
    /* Too big for one buffer: every path starts at the TX, so split the surface
     * there into four quadrants. If not even those fit, or for tiles astride
     * two of them, upload just the TX-to-tile bounding box. */
    bool crop = surf_bytes > max_alloc || (double)surf_bytes > 0.7 * (double)global_mem;
    if (getenv("ULTRA_FORCE_CROP")) crop = true;
    fprintf(stderr, "opencl device: %s (%s), surface %zu MB%s\n", pick.name, fp64 ? "FP64" : "FP32",
            surf_bytes >> 20, crop ? ", split at the transmitter" : "");

    /* A piece of the surface on the device, with its tables of peaks. */
    struct Piece {
        cl_mem surf = NULL, near = NULL, far = NULL;
        int near_w = 0, far_w = 0;
    };
    auto release = [](Piece &m) {
        for (cl_mem b : {m.surf, m.near, m.far}) if (b) clReleaseMemObject(b);
        m = Piece();
    };
    /* Highest value around every block of `block` cells of a w * h grid. */
    auto peaks = [&](cl_kernel k, cl_mem from, int w, int h, int block, int *out_w) -> cl_mem {
        size_t gw = (w + block - 1) / block, gh = (h + block - 1) / block;
        cl_mem out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, gw * gh * sizeof(int16_t), NULL, &e);
        CL_CHECK(e);
        *out_w = (int)gw;
        CL_CHECK(clSetKernelArg(k, 0, sizeof(from), &from));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(w), &w));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(h), &h));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(out), &out));
        CL_CHECK(clSetKernelArg(k, 4, sizeof(int), out_w));
        for (size_t r = 0; r < gh; r += 256) {  /* in slices, like the tiles */
            size_t offset[2] = {0, r}, global[2] = {gw, std::min<size_t>(256, gh - r)};
            CL_CHECK(clEnqueueNDRangeKernel(q, k, 2, offset, global, NULL, 0, NULL, NULL));
            CL_CHECK(clFinish(q));
        }
        return out;
    };
    auto upload = [&](int ox, int oy, int sw, int sh) -> Piece {
        Piece m;
        m.surf = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)sw * sh * sizeof(int16_t), NULL, &e);
        CL_CHECK(e);
        size_t zero[3] = {0, 0, 0}, host[3] = {(size_t)ox * 2, (size_t)oy, 0};
        size_t region[3] = {(size_t)sw * 2, (size_t)sh, 1}, pitch = (size_t)params.width * 2;
        CL_CHECK(clEnqueueWriteBufferRect(q, m.surf, CL_TRUE, zero, host, region, (size_t)sw * 2, 0,
                                          pitch, 0, surface, 0, NULL, NULL));
        int near_h = (sh + 7) / 8;
        m.near = peaks(build_near, m.surf, sw, sh, 8, &m.near_w);      /* 1 << NEAR_SHIFT */
        m.far = peaks(build_far, m.near, m.near_w, near_h, 8, &m.far_w); /* FAR - NEAR */
        return m;
    };
    Piece whole;
    if (!crop) whole = upload(0, 0, params.width, params.height);

    Piece quads[4];
    int quad_col = -1, quad_row = -1;
    bool use_quads = (double)surf_bytes <= 0.7 * (double)global_mem;
    auto compute = [&](const UltraParams &p, const UltraTile &t, UltraOutput &out) -> bool {
        int ox = 0, oy = 0, sw = p.width, sh = p.height;
        Piece piece = whole;
        bool temporary = false;
        if (crop) {
            int x1 = t.x0 + (t.w - 1) * t.step, y1 = t.y0 + (t.h - 1) * t.step;
            int right = t.x0 >= p.tx_col, below = t.y0 >= p.tx_row;
            int qw = right ? p.width - p.tx_col : p.tx_col + 1;
            int qh = below ? p.height - p.tx_row : p.tx_row + 1;
            if (use_quads && (right || x1 <= p.tx_col) && (below || y1 <= p.tx_row) &&
                (size_t)qw * qh * 2 <= max_alloc) {
                if (quad_col != p.tx_col || quad_row != p.tx_row) {
                    for (Piece &m : quads) release(m);
                    quad_col = p.tx_col;
                    quad_row = p.tx_row;
                }
                ox = right ? p.tx_col : 0;
                oy = below ? p.tx_row : 0;
                sw = qw;
                sh = qh;
                Piece &m = quads[right + 2 * below];
                if (!m.surf) m = upload(ox, oy, sw, sh);
                piece = m;
            } else {
                ox = std::min(p.tx_col, t.x0);
                oy = std::min(p.tx_row, t.y0);
                sw = std::max(p.tx_col, x1) - ox + 1;
                sh = std::max(p.tx_row, y1) - oy + 1;
                piece = upload(ox, oy, sw, sh);
                temporary = true;
            }
        }
        size_t n = (size_t)t.w * (size_t)t.h;
        cl_mem d_sig = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n * 2, NULL, &e);
        CL_CHECK(e);
        cl_mem d_mask = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n, NULL, &e);
        CL_CHECK(e);
        cl_mem d_err = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof(out.errs), out.errs, &e);
        CL_CHECK(e);

        cl_uint a = 0;
        auto arg = [&](size_t size, const void *v) { CL_CHECK(clSetKernelArg(kern, a, size, v)); a++; };
        auto arg_i = [&](int v) { arg(sizeof(v), &v); };
        auto arg_r = [&](double v) {
            float f = (float)v;
            if (fp64) arg(sizeof(v), &v); else arg(sizeof(f), &f);
        };
        cl_long radius2 = p.radius2;
        arg(sizeof(cl_mem), &piece.surf); arg_i(sw); arg_i(sh);
        arg(sizeof(cl_mem), &piece.near); arg(sizeof(cl_mem), &piece.far); arg_i(piece.near_w); arg_i(piece.far_w);
        arg_i(p.tx_col - ox); arg_i(p.tx_row - oy); arg_r(p.resolution);
        arg_r(p.tx_height); arg_r(p.rx_height);
        arg_r(p.eps); arg_r(p.sgm); arg_r(p.bend);
        arg_r(p.freq); arg_i(p.climate); arg_i(p.pol); arg_r(qerfi(p.conf)); arg_r(qerfi(p.rel));
        arg_r(p.link_const); arg_r(p.rx_sensitivity);
        arg_i(t.x0 - ox); arg_i(t.y0 - oy); arg_i(t.w);
        cl_uint row_arg = a;
        arg_i(0); arg_i(t.step); arg(sizeof(radius2), &radius2); arg_i(p.rough);
        arg(sizeof(d_sig), &d_sig); arg(sizeof(d_mask), &d_mask); arg(sizeof(d_err), &d_err);

        /* Submit in row slices of roughly 0.2 s: short enough for the display
         * watchdog and to keep a desktop on the same GPU responsive. */
        size_t local[2] = {8, 4};
        size_t gw = ((size_t)t.w + local[0] - 1) / local[0] * local[0];
        int rows = (int)std::max<size_t>(4, std::min<size_t>((size_t)t.h, 65536 / gw) / 4 * 4);
        for (int r = 0; r < t.h;) {
            int slice = std::min(rows, t.h - r);
            size_t global[2] = {gw, (size_t)slice};
            if (slice % 4) local[1] = 1;
            CL_CHECK(clSetKernelArg(kern, row_arg, sizeof(int), &r));
            auto t0 = std::chrono::steady_clock::now();
            CL_CHECK(clEnqueueNDRangeKernel(q, kern, 2, NULL, global, local, 0, NULL, NULL));
            CL_CHECK(clFinish(q));
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            r += slice;
            double scale = std::max(0.5, std::min(4.0, 0.2 / std::max(dt, 1e-4)));
            rows = std::max(4, (int)(slice * scale) / 4 * 4);
        }
        CL_CHECK(clEnqueueReadBuffer(q, d_sig, CL_TRUE, 0, n * 2, out.signal.data(), 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(q, d_mask, CL_TRUE, 0, n, out.mask.data(), 0, NULL, NULL));
        CL_CHECK(clEnqueueReadBuffer(q, d_err, CL_TRUE, 0, sizeof(out.errs), out.errs, 0, NULL, NULL));
        clReleaseMemObject(d_sig);
        clReleaseMemObject(d_mask);
        clReleaseMemObject(d_err);
        if (temporary) release(piece);
        return true;
    };
    return ultra_main_loop(argc, argv, params, compute);
}
