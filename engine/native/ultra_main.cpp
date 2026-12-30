/* CPU runner for the ultra DSM path, and the reference the GPU kernel is
 * validated against: SPLAT!'s point_to_point_ITM over one measured terrain
 * profile per output cell.  See ultra_common.h for the command interface. */

#include "ultra_common.h"

#include <atomic>
#include <thread>

void point_to_point_ITM(double elev[], double tht_m, double rht_m,
                        double eps_dielect, double sgm_conductivity,
                        double eno_ns_surfref, double frq_mhz,
                        int radio_climate, int pol, double conf, double rel,
                        double &dbloss, char *strmode, int &errnum);

static int64_t ray_step(int delta, int segs) {
    int64_t a = llabs((long long)delta);
    int64_t q = ((a << 32) + (segs >> 1)) / segs;
    return delta < 0 ? -q : q;
}

int main(int argc, char **argv) {
    UltraParams params;
    if (!ultra_parse(argc, argv, &params)) return 2;
    if (params.rough) { fprintf(stderr, "--rough needs a GPU\n"); return 2; }
    const int16_t *surface = ultra_map_surface(params);
    if (!surface) return 1;

    auto compute = [surface](const UltraParams &p, const UltraTile &t, UltraOutput &out) -> bool {
        unsigned hw = std::thread::hardware_concurrency();
        int workers = p.threads > 0 ? p.threads : (hw ? (int)hw : 1);
        workers = std::max(1, std::min(workers, t.h));
        std::atomic<int> next_row(0);
        std::vector<std::vector<int>> errs((size_t)workers, std::vector<int>(6, 0));

        auto run = [&](int wi) {
            std::vector<double> elev;
            char mode[100];
            for (int lr; (lr = next_row++) < t.h;) {
                int row = t.y0 + lr * t.step;
                for (int lc = 0; lc < t.w; lc++) {
                    size_t idx = (size_t)lr * (size_t)t.w + (size_t)lc;
                    int col = t.x0 + lc * t.step;
                    int dx = col - p.tx_col, dy = row - p.tx_row;
                    if (p.radius2 >= 0 && (long long)dx * dx + (long long)dy * dy > p.radius2) {
                        out.signal[idx] = ULTRA_NO_SIGNAL;
                        out.mask[idx] = 0;
                        continue;
                    }
                    double cells = sqrt((double)dx * dx + (double)dy * dy);
                    int segs = std::max(1, (int)ceil(cells));
                    elev.resize((size_t)segs + 16);
                    elev[0] = (double)segs;
                    elev[1] = std::max(p.resolution, cells * p.resolution) / segs;
                    /* same 32.32 fixed-point walk as itm_kernel.cl, so both runners
                     * sample identical cells even on exact .5 ties */
                    int64_t sc = ray_step(dx, segs), sr = ray_step(dy, segs);
                    int64_t c = ((int64_t)p.tx_col << 32) + 0x80000000LL;
                    int64_t r = ((int64_t)p.tx_row << 32) + 0x80000000LL;
                    for (int i = 0; i <= segs; i++, c += sc, r += sr)
                        elev[(size_t)i + 2] =
                            (double)surface[(size_t)(r >> 32) * (size_t)p.width + (size_t)(c >> 32)];
                    for (size_t i = (size_t)segs + 3; i < elev.size(); i++) elev[i] = elev[(size_t)segs + 2];
                    double loss = 0.0;
                    int errnum = 0;
                    point_to_point_ITM(elev.data(), p.tx_height, p.rx_height, p.eps, p.sgm, p.bend,
                                       p.freq, p.climate, p.pol, p.conf, p.rel, loss, mode, errnum);
                    errs[(size_t)wi][errnum >= 0 && errnum < 5 ? errnum : 5]++;
                    double dbm = p.link_const - loss;
                    long v = lround(dbm * 10.0);
                    out.signal[idx] = (int16_t)std::max(-32767L, std::min(32767L, v));
                    out.mask[idx] = dbm >= p.rx_sensitivity ? 1 : 0;
                }
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < workers; i++) pool.push_back(std::thread(run, i));
        for (std::thread &th : pool) th.join();
        for (int w = 0; w < workers; w++)
            for (int i = 0; i < 6; i++) out.errs[i] += errs[(size_t)w][(size_t)i];
        return true;
    };
    return ultra_main_loop(argc, argv, params, compute);
}
