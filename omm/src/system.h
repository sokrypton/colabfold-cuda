// An exported system (omm/tools/export_system.py's flat binary): parameters, exceptions, OpenMM's reference forces.
#pragma once
#include <cstdio>
#include <cstdint>
#include <memory>
#include <vector>
#include <string>
#include <stdexcept>

namespace omm {

struct HostSystem {
    int n = 0, nexc = 0;
    double box[3], cutoff, tol;
    double boxOff[3] = {0, 0, 0};                      // OpenMM's reduced triclinic box's off-diagonal (b_x, c_x, c_y); zero: rectangular
    std::vector<double> pos, q, sig, eps;              // pos: n*3
    std::vector<int> ei, ej;
    std::vector<double> eqq, esig, eeps;
    std::vector<double> ref_force; double ref_energy = 0;
    // the rest of the system (present in exports since 2026-11-23; nbtest does not need it)
    bool full = false;
    std::vector<double> mass;
    std::vector<int> bi, bj; std::vector<double> br0, bk;
    std::vector<int> ai, aj, ak; std::vector<double> at0, akk;
    std::vector<int> ti, tj, tk, tl, tn; std::vector<double> tph, tkk;
    std::vector<int> ci, cj; std::vector<double> cd;
    std::vector<double> all_force; double all_energy = 0;
    double disp = 0;                                   // the dispersion correction's coefficient (the correction: disp / V)

    static HostSystem load(const std::string& path) {
        struct FileCloser { void operator()(FILE* p) const { if (p) fclose(p); } };
        std::unique_ptr<FILE, FileCloser> fp(fopen(path.c_str(), "rb"));
        if (!fp) throw std::runtime_error("cannot open " + path);
        FILE* f = fp.get();
        HostSystem s; int32_t h[3];
        auto rd = [&](void* p, size_t sz, size_t cnt) { if (fread(p, sz, cnt, f) != cnt) throw std::runtime_error("short read: " + path); };
        auto rdCount = [&]() {
            int32_t m = 0;
            rd(&m, 4, 1);
            if (m < 0) throw std::runtime_error("negative section count: " + path);
            return m;
        };
        rd(h, 4, 3);
        if (h[0] != 0x4f4d4d31) throw std::runtime_error(path + " is not an omm system (magic)");
        if (h[1] < 0 || h[2] < 0) throw std::runtime_error("negative atom or exception count: " + path);
        s.n = h[1]; s.nexc = h[2];
        double hd[5]; rd(hd, 8, 5);
        s.box[0] = hd[0]; s.box[1] = hd[1]; s.box[2] = hd[2]; s.cutoff = hd[3]; s.tol = hd[4];
        auto vec = [&](std::vector<double>& v, size_t cnt) { v.resize(cnt); rd(v.data(), 8, cnt); };
        vec(s.pos, 3 * (size_t)s.n); vec(s.q, s.n); vec(s.sig, s.n); vec(s.eps, s.n);
        s.ei.resize(s.nexc); s.ej.resize(s.nexc); rd(s.ei.data(), 4, s.nexc); rd(s.ej.data(), 4, s.nexc);
        vec(s.eqq, s.nexc); vec(s.esig, s.nexc); vec(s.eeps, s.nexc);
        vec(s.ref_force, 3 * (size_t)s.n); rd(&s.ref_energy, 8, 1);
        s.mass.resize(s.n);
        bool hasFull = false;
        if (s.n == 0) {
            const int ch = fgetc(f);
            if (ch != EOF) {
                ungetc(ch, f);
                hasFull = true;
            }
        } else {
            const size_t got = fread(s.mass.data(), 8, s.n, f);
            if (got == (size_t)s.n) hasFull = true;
            else if (got > 0) throw std::runtime_error("short read: " + path);
        }
        if (hasFull) {
            s.full = true;
            int32_t m = rdCount();
            for (int k = 0; k < m; k++) { int32_t ij[2]; double v[2]; rd(ij, 4, 2); rd(v, 8, 2); s.bi.push_back(ij[0]); s.bj.push_back(ij[1]); s.br0.push_back(v[0]); s.bk.push_back(v[1]); }
            m = rdCount();
            for (int k = 0; k < m; k++) { int32_t ij[3]; double v[2]; rd(ij, 4, 3); rd(v, 8, 2); s.ai.push_back(ij[0]); s.aj.push_back(ij[1]); s.ak.push_back(ij[2]); s.at0.push_back(v[0]); s.akk.push_back(v[1]); }
            m = rdCount();
            for (int k = 0; k < m; k++) { int32_t ij[5]; double v[2]; rd(ij, 4, 5); rd(v, 8, 2);
                s.ti.push_back(ij[0]); s.tj.push_back(ij[1]); s.tk.push_back(ij[2]); s.tl.push_back(ij[3]); s.tn.push_back(ij[4]); s.tph.push_back(v[0]); s.tkk.push_back(v[1]); }
            m = rdCount();
            for (int k = 0; k < m; k++) { int32_t ij[2]; double v; rd(ij, 4, 2); rd(&v, 8, 1); s.ci.push_back(ij[0]); s.cj.push_back(ij[1]); s.cd.push_back(v); }
            vec(s.all_force, 3 * (size_t)s.n); rd(&s.all_energy, 8, 1);
            if (fread(&s.disp, 8, 1, f) != 1) s.disp = 0;   // (older exports end here: no dispersion correction)
        }
        return s;
    }
};

}  // namespace omm
