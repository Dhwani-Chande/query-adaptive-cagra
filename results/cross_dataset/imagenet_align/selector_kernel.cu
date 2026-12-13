
extern "C" __global__
void score_kernel(const float* d, const int kf, const float* qnorm, const int dim,
                  const float* cs, const int nc,
                  const double* mu, const double* sd, const double* w, const double b, const int nf,
                  const double thr, double* score, unsigned char* flag, const int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const float* di = d + (long long)i * kf;
    double m = 0.0, var = 0.0;
    for (int j=0; j<kf; j++) m += (double)di[j];
    m /= kf;
    for (int j=0; j<kf; j++) { double delta = (double)di[j] - m; var += delta * delta; }
    var /= kf;
    float f[10];
    f[0] = di[0]; f[1] = di[9]; f[2] = di[kf - 1];
    f[3] = di[9] - di[0]; f[4] = di[kf - 1] - di[9];
    f[5] = (float)sqrt(var);
    f[6] = qnorm[i];
    if (nc > 0) {
        const float* ci = cs + (long long)i * nc;
        float t0 = -1e30f, t1 = -1e30f, t2 = -1e30f, t3 = -1e30f;
        for (int j = 0; j < nc; j++) {
            float v = ci[j];
            if (v > t3) {
                if (v > t0) { t3 = t2; t2 = t1; t1 = t0; t0 = v; }
                else if (v > t1) { t3 = t2; t2 = t1; t1 = v; }
                else if (v > t2) { t3 = t2; t2 = v; }
                else { t3 = v; }
            }
        }
        float m4 = 0.25f * (t0 + t1 + t2 + t3);
        f[7] = t0; f[8] = m4; f[9] = t0 - m4;
    }
    double z = b;
    for (int j = 0; j < nf; j++) z += (f[j] - mu[j]) / sd[j] * w[j];
    score[i] = z;
    flag[i] = z > thr ? 1 : 0;
}
