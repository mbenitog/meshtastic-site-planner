/* Shared front end of the two ultra runners (CPU: ultra_main.cpp, GPU:
 * ultra_cli_opencl.cpp): argument parsing, surface mapping, tile output and
 * the command loop.  Each runner only supplies a compute() callback.
 *
 * One-shot:   --tile-x0 .. --tile-h   compute one tile and exit.
 * Persistent: --serve                 read commands from stdin, one per line:
 *
 *   tx <col> <row> <height_m>
 *       Move the transmitter (grid cells).
 *   tile <x0> <y0> <w> <h> <step> <prefix>
 *       Compute w*h cells starting at grid cell (x0,y0), every <step> cells,
 *       into <prefix>.signal_i16le.bin (dBm x 10, int16), then print
 *       "done <x0> <y0> <covered> <computed> <err0> .. <err5>".
 *
 * The surface is loaded once per process, so a job costs one start-up per
 * device instead of one per tile.  Files are written to a temporary name and
 * renamed, so a file that exists is always complete. */
#ifndef ULTRA_COMMON_H
#define ULTRA_COMMON_H

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

/* Signal value of cells outside the requested radius. */
static const int16_t ULTRA_NO_SIGNAL = -32768;

struct UltraParams {
    const char *surface_path;
    int width, height;
    double resolution;
    int tx_col, tx_row;
    double tx_height, rx_height, freq;
    double eps, sgm, bend, conf, rel;
    int climate, pol;
    double link_const;      /* dBm = link_const - path loss */
    double rx_sensitivity;
    long long radius2;      /* squared radius in cells, < 0 = unlimited */
    int threads;
    bool rough;             /* ridges between the horizons (GPU runner only) */
};

struct UltraTile {
    int x0, y0, w, h, step;
};

struct UltraOutput {
    std::vector<int16_t> signal;
    std::vector<uint8_t> mask;
    int errs[6];
};

static const char *arg_s(int argc, char **argv, const char *name) {
    for (int i = 1; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return NULL;
}
static bool arg_flag(int argc, char **argv, const char *name) {
    for (int i = 1; i < argc; i++)
        if (strcmp(argv[i], name) == 0) return true;
    return false;
}
static double arg_f(int argc, char **argv, const char *name, double fallback) {
    const char *v = arg_s(argc, argv, name);
    return v ? atof(v) : fallback;
}
static double arg_req(int argc, char **argv, const char *name, bool *ok) {
    const char *v = arg_s(argc, argv, name);
    if (!v) { fprintf(stderr, "missing required argument %s\n", name); *ok = false; return 0; }
    return atof(v);
}
static int clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static bool ultra_parse(int argc, char **argv, UltraParams *p) {
    bool ok = true;
    p->surface_path = arg_s(argc, argv, "--surface");
    if (!p->surface_path) { fprintf(stderr, "missing required argument --surface\n"); ok = false; }
    p->width = (int)arg_req(argc, argv, "--width", &ok);
    p->height = (int)arg_req(argc, argv, "--height", &ok);
    double min_x = arg_req(argc, argv, "--min-x", &ok);
    double max_y = arg_req(argc, argv, "--max-y", &ok);
    p->resolution = arg_req(argc, argv, "--resolution-m", &ok);
    double tx_x = arg_req(argc, argv, "--tx-x", &ok);
    double tx_y = arg_req(argc, argv, "--tx-y", &ok);
    p->tx_height = arg_req(argc, argv, "--tx-height-m", &ok);
    p->rx_height = arg_req(argc, argv, "--rx-height-m", &ok);
    p->freq = arg_req(argc, argv, "--freq-mhz", &ok);
    double tx_power = arg_req(argc, argv, "--tx-power-w", &ok);
    double tx_gain = arg_req(argc, argv, "--tx-gain-dbi", &ok);
    double rx_gain = arg_req(argc, argv, "--rx-gain-dbi", &ok);
    p->rx_sensitivity = arg_req(argc, argv, "--rx-sensitivity-dbm", &ok);
    p->eps = arg_f(argc, argv, "--dielect", 15.0);
    p->sgm = arg_f(argc, argv, "--conductivity", 0.005);
    p->bend = arg_f(argc, argv, "--bend", 301.0);
    p->climate = (int)arg_f(argc, argv, "--climate", 5);
    p->pol = (int)arg_f(argc, argv, "--pol", 1);
    p->conf = arg_f(argc, argv, "--conf", 0.95);
    p->rel = arg_f(argc, argv, "--rel", 0.95);
    p->threads = (int)arg_f(argc, argv, "--threads", 0);
    p->rough = arg_flag(argc, argv, "--rough");
    if (!ok || p->width <= 0 || p->height <= 0 || p->resolution <= 0 || p->freq <= 0 || tx_power <= 0)
        return false;
    double radius_m = arg_f(argc, argv, "--radius-m", -1.0);
    double rc = radius_m / p->resolution;
    p->radius2 = radius_m > 0 ? (long long)floor(rc * rc) : -1;
    /* gains are dBi, so this is EIRP plus receive gain minus cable losses */
    p->link_const = 10.0 * log10(tx_power * 1000.0) + tx_gain + rx_gain -
                    arg_f(argc, argv, "--loss-db", 0.0);
    p->tx_col = clamp_i((int)llround((tx_x - min_x) / p->resolution), 0, p->width - 1);
    p->tx_row = clamp_i((int)llround((max_y - tx_y) / p->resolution), 0, p->height - 1);
    return true;
}

static const int16_t *ultra_map_surface(const UltraParams &p) {
    size_t bytes = (size_t)p.width * (size_t)p.height * sizeof(int16_t);
    int fd = open(p.surface_path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "failed to open %s\n", p.surface_path); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < bytes) {
        fprintf(stderr, "surface file %s is shorter than %dx%d cells\n", p.surface_path, p.width, p.height);
        close(fd);
        return NULL;
    }
    void *m = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { fprintf(stderr, "mmap failed for %s\n", p.surface_path); return NULL; }
    return (const int16_t *)m;
}

static bool ultra_write(const std::string &path, const void *data, size_t bytes) {
    std::string tmp = path + ".tmp";
    FILE *fp = fopen(tmp.c_str(), "wb");
    if (!fp) { fprintf(stderr, "cannot write %s\n", tmp.c_str()); return false; }
    bool ok = fwrite(data, 1, bytes, fp) == bytes;
    ok = (fclose(fp) == 0) && ok;
    if (!ok) { fprintf(stderr, "short write to %s (disk full?)\n", tmp.c_str()); return false; }
    return rename(tmp.c_str(), path.c_str()) == 0;
}

typedef std::function<bool(const UltraParams &, const UltraTile &, UltraOutput &)> UltraCompute;

static bool ultra_run_tile(const UltraParams &p, const UltraTile &t, const std::string &prefix,
                           const UltraCompute &compute) {
    if (t.x0 < 0 || t.y0 < 0 || t.w <= 0 || t.h <= 0 || t.step <= 0 ||
        (long long)t.x0 + (long long)(t.w - 1) * t.step >= p.width ||
        (long long)t.y0 + (long long)(t.h - 1) * t.step >= p.height) {
        fprintf(stderr, "invalid tile bounds\n");
        return false;
    }
    size_t n = (size_t)t.w * (size_t)t.h;
    UltraOutput out;
    out.signal.resize(n);
    out.mask.resize(n);
    memset(out.errs, 0, sizeof(out.errs));
    if (!compute(p, t, out)) return false;
    long long covered = 0, computed = 0;
    for (size_t i = 0; i < n; i++) {
        covered += out.mask[i];
        computed += out.signal[i] != ULTRA_NO_SIGNAL;
    }
    if (!ultra_write(prefix + ".signal_i16le.bin", out.signal.data(), n * sizeof(int16_t))) return false;
    printf("done %d %d %lld %lld %d %d %d %d %d %d\n", t.x0, t.y0, covered, computed,
           out.errs[0], out.errs[1], out.errs[2], out.errs[3], out.errs[4], out.errs[5]);
    fflush(stdout);
    return true;
}

static int ultra_main_loop(int argc, char **argv, UltraParams &p, const UltraCompute &compute) {
    if (!arg_flag(argc, argv, "--serve")) {
        const char *prefix = arg_s(argc, argv, "--out");
        if (!prefix) { fprintf(stderr, "missing required argument --out\n"); return 2; }
        UltraTile t;
        t.x0 = (int)arg_f(argc, argv, "--tile-x0", 0);
        t.y0 = (int)arg_f(argc, argv, "--tile-y0", 0);
        t.step = (int)arg_f(argc, argv, "--step", 1);
        t.w = (int)arg_f(argc, argv, "--tile-w", (p.width - t.x0 + t.step - 1) / t.step);
        t.h = (int)arg_f(argc, argv, "--tile-h", (p.height - t.y0 + t.step - 1) / t.step);
        return ultra_run_tile(p, t, prefix, compute) ? 0 : 1;
    }
    printf("ready\n");
    fflush(stdout);
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        UltraTile t;
        int off = 0;
        double h;
        int c, r;
        if (sscanf(line, "tx %d %d %lf", &c, &r, &h) == 3) {
            p.tx_col = clamp_i(c, 0, p.width - 1);
            p.tx_row = clamp_i(r, 0, p.height - 1);
            p.tx_height = h;
        } else if (sscanf(line, "tile %d %d %d %d %d %n", &t.x0, &t.y0, &t.w, &t.h, &t.step, &off) == 5 && off) {
            std::string prefix(line + off);
            while (!prefix.empty() && (prefix[prefix.size() - 1] == '\n' || prefix[prefix.size() - 1] == '\r'))
                prefix.resize(prefix.size() - 1);
            if (!ultra_run_tile(p, t, prefix, compute)) return 1;
        } else {
            fprintf(stderr, "unknown command: %s", line);
            return 2;
        }
    }
    return 0;
}

#endif
