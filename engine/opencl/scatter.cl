/* Power that mountain slopes scatter towards places without a direct path.
 *
 * Bistatic radar equation with a diffuse surface. A patch of ground that gets
 * power P (on the antenna of a node placed there) sends to a receiver at a
 * distance d
 *
 *     P * gamma * cos(incidence) * area / (4 pi d^2)
 *
 * gamma = -21.1 dB was measured at 900 MHz on wooded slopes (Driessen, IEEE
 * JSAC 18-3, 2000). Everything but d comes in patches[].w (scatter.py); here
 * the patches in sight of each receiver are added up. Powers in mW. */

/* z: height; n: unit normal, x east and y south; w: strength in mW m^2 */
typedef struct { float z, nx, ny, w; } patch_t;

/* One work-item per cell of a coarse grid. A patch is `per` cells wide. */
__kernel void scatter(__global const float* ground, __global const float* direct, int w, int h,
                      __global const patch_t* patches, int pw, int ph, int per,
                      float cell, float rx_height, float wavelength, float qc,
                      float reach, float floor_mw, int row_start, __global float* out)
{
    int c = (int)get_global_id(0), r = row_start + (int)get_global_id(1);
    size_t at = (size_t)r * (size_t)w + (size_t)c;
    out[at] = 0.0f;
    float here = direct[at];
    if (here < 0.0f) return;                    /* outside the radius */
    /* Thousands of patches this weak would not add up to 1 dB. */
    float least = 1e-4f * fmax(here, floor_mw);
    float z0 = ground[at] + rx_height, sum = 0.0f;
    float size = (float)per * cell, mid = 0.5f * (float)(per - 1);
    float near2 = 2.25f * size * size, far2 = reach * reach;
    int span = (int)ceil(reach / size), pc = c / per, pr = r / per;
    for (int j = max(0, pr - span); j <= min(ph - 1, pr + span); j++) {
        for (int i = max(0, pc - span); i <= min(pw - 1, pc + span); i++) {
            patch_t p = patches[(size_t)j * (size_t)pw + (size_t)i];
            float dc = (float)(i * per) + mid - (float)c, dr = (float)(j * per) + mid - (float)r;
            float d2 = (dc * dc + dr * dr) * cell * cell;
            if (d2 < near2 || d2 > far2) continue;
            float power = p.w / d2;
            if (power < least) continue;
            /* does the slope face the receiver? */
            float nz = sqrt(fmax(0.0f, 1.0f - p.nx * p.nx - p.ny * p.ny));
            if (-(p.nx * dc + p.ny * dr) * cell + nz * (z0 - p.z) <= 0.0f) continue;

            /* worst obstacle in between, as (v^2 with its sign) * wavelength / (2 d) */
            float d = sqrt(d2), spare = 10.0f * log10(power / least);
            float vmax = spare > 13.0f ? pow(10.0f, (spare - 13.0f) / 20.0f) + 0.5f : 1.5f;
            float scale = 2.0f * d / wavelength, limit = vmax * vmax / scale, worst = -1.0f / scale;
            int n = (int)(d / cell);
            float step = d / (float)n, zs = (p.z - z0) / d;
            for (int k = 1; k < n - per / 2; k++) {
                float a = (float)k * step, b = d - a, t = (float)k / (float)n;
                int x = clamp((int)((float)c + dc * t + 0.5f), 0, w - 1);
                int y = clamp((int)((float)r + dr * t + 0.5f), 0, h - 1);
                float up = ground[(size_t)y * (size_t)w + (size_t)x] - z0 - zs * a + qc * a * b;
                worst = fmax(worst, up * fabs(up) / (a * b));
                if (worst > limit) break;
            }
            if (worst > limit) continue;
            float v = sqrt(fabs(worst) * scale);
            if (worst < 0.0f) v = -v;
            if (v > -0.78f) {
                float u = v - 0.1f, f = sqrt(u * u + 1.0f) + u;
                power *= 0.2042f / (f * f);     /* 10^(-0.69) */
            }
            sum += power;
        }
    }
    out[at] = sum;
}
