// Mishin copper EAM1 and the fcc crystal, shared by the copper tests.

#[allow(dead_code)]
mod mishin_copper {
    //! The functions are the EAM1 form of Mishin, Mehl, Papaconstantopoulos,
    //! Voter, and Kress, Phys. Rev. B 63, 224106 (2001),
    //! doi:10.1103/PhysRevB.63.224106, Table I.

    use ndarray::{Array1, ArrayView1};

    pub const RC: f64 = 5.50679;
    pub const H_CUT: f64 = 0.50037;
    pub const E1: f64 = 2.01458e2;
    pub const E2: f64 = 6.59288e-3;
    pub const R01: f64 = 0.83591;
    pub const R02: f64 = 4.46867;
    pub const ALPHA1: f64 = 2.97758;
    pub const ALPHA2: f64 = 1.54927;
    pub const DELTA: f64 = 0.86225e-2;
    pub const RS: [f64; 3] = [2.24000, 1.80000, 1.20000];
    pub const S_REP: [f64; 3] = [4.0, 40.0, 1.15000e3];
    pub const DENSITY_A: f64 = 3.80362;
    pub const R03: f64 = -2.19885;
    pub const R04: f64 = -2.61984e2;
    pub const BETA1: f64 = 0.17394;
    pub const BETA2: f64 = 5.35661e2;
    pub const F0: f64 = -2.28235;
    pub const F2: f64 = 1.35535;
    pub const Q1: f64 = -1.27775;
    pub const Q2: f64 = -0.86074;
    pub const Q3: f64 = 1.78804;
    pub const Q4: f64 = 2.97571;
    pub const EMB_Q1: f64 = 0.40000;
    pub const EMB_Q2: f64 = 0.30000;

    pub fn cutoff_weight(r: f64) -> (f64, f64) {
        let x = (r - RC) / H_CUT;
        if x >= 0.0 {
            return (0.0, 0.0);
        }
        let x2 = x * x;
        let x4 = x2 * x2;
        let den = 1.0 + x4;
        let psi = x4 / den;
        let dpsi = 4.0 * x * x2 / (den * den) / H_CUT;
        (psi, dpsi)
    }

    pub fn morse(r: f64, r0: f64, alpha: f64) -> (f64, f64) {
        let z = -alpha * (r - r0);
        let e1 = z.exp();
        let e2 = (2.0 * z).exp();
        (e2 - 2.0 * e1, 2.0 * alpha * (e1 - e2))
    }

    pub fn pair(r: f64) -> (f64, f64) {
        if r >= RC {
            return (0.0, 0.0);
        }
        let (m1, dm1) = morse(r, R01, ALPHA1);
        let (m2, dm2) = morse(r, R02, ALPHA2);
        let (psi, dpsi) = cutoff_weight(r);
        let core = E1 * m1 + E2 * m2 + DELTA;
        let mut value = core * psi;
        let mut slope = (E1 * dm1 + E2 * dm2) * psi + core * dpsi;
        for (&rs, &strength) in RS.iter().zip(S_REP.iter()) {
            if r < rs {
                let gap = rs - r;
                let gap3 = gap * gap * gap;
                value -= strength * gap * gap3;
                slope += 4.0 * strength * gap3;
            }
        }
        (value, slope)
    }

    pub fn density(r: f64) -> (f64, f64) {
        if r >= RC {
            return (0.0, 0.0);
        }
        let (psi, dpsi) = cutoff_weight(r);
        let d3 = r - R03;
        let g1 = (-BETA1 * d3 * d3).exp();
        let dg1 = g1 * (-2.0 * BETA1 * d3);
        let arg = -BETA2 * (r - R04);
        let (g2, dg2) = if arg < -700.0 {
            (0.0, 0.0)
        } else {
            let g2 = arg.exp();
            (g2, -BETA2 * g2)
        };
        let inner = DENSITY_A * g1 + g2;
        let dinner = DENSITY_A * dg1 + dg2;
        (inner * psi, dinner * psi + inner * dpsi)
    }

    pub fn embed(rho: f64) -> (f64, f64) {
        let x = rho - 1.0;
        let x2 = x * x;
        let x3 = x2 * x;
        if rho < 1.0 {
            let value = F0 + 0.5 * F2 * x2 + Q1 * x3 + Q2 * x2 * x2 + Q3 * x2 * x3 + Q4 * x3 * x3;
            let slope =
                F2 * x + 3.0 * Q1 * x2 + 4.0 * Q2 * x3 + 5.0 * Q3 * x2 * x2 + 6.0 * Q4 * x2 * x3;
            (value, slope)
        } else {
            let num = F0 + 0.5 * F2 * x2 + Q1 * x3 + EMB_Q1 * x2 * x2;
            let den = 1.0 + EMB_Q2 * x3;
            let dnum = F2 * x + 3.0 * Q1 * x2 + 4.0 * EMB_Q1 * x3;
            let dden = 3.0 * EMB_Q2 * x2;
            (num / den, (dnum * den - num * dden) / (den * den))
        }
    }

    pub struct Pair {
        pub i: usize,
        pub j: usize,
        pub d: [f64; 3],
        pub r: f64,
    }

    #[allow(clippy::needless_range_loop)]
    pub fn eam_eval(
        positions: ArrayView1<f64>,
        cell: [[f64; 3]; 3],
    ) -> (f64, Array1<f64>, [[f64; 3]; 3]) {
        let n = positions.len() / 3;
        let lengths = [0, 1, 2].map(|row| {
            (cell[row][0] * cell[row][0]
                + cell[row][1] * cell[row][1]
                + cell[row][2] * cell[row][2])
                .sqrt()
        });
        let min_len = lengths.into_iter().fold(f64::MAX, f64::min);
        let nimg = ((RC / min_len).ceil() as i32).max(1);
        let cutoff2 = RC * RC;
        let mut pairs = Vec::new();
        for i in 0..n {
            let ri = [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]];
            for j in i..n {
                let rj = [positions[3 * j], positions[3 * j + 1], positions[3 * j + 2]];
                for sx in -nimg..=nimg {
                    for sy in -nimg..=nimg {
                        for sz in -nimg..=nimg {
                            if i == j && !positive_image(sx, sy, sz) {
                                continue;
                            }
                            let shift = [
                                sx as f64 * cell[0][0]
                                    + sy as f64 * cell[1][0]
                                    + sz as f64 * cell[2][0],
                                sx as f64 * cell[0][1]
                                    + sy as f64 * cell[1][1]
                                    + sz as f64 * cell[2][1],
                                sx as f64 * cell[0][2]
                                    + sy as f64 * cell[1][2]
                                    + sz as f64 * cell[2][2],
                            ];
                            let d = [
                                rj[0] + shift[0] - ri[0],
                                rj[1] + shift[1] - ri[1],
                                rj[2] + shift[2] - ri[2],
                            ];
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if r2 > 1e-16 && r2 < cutoff2 {
                                pairs.push(Pair {
                                    i,
                                    j,
                                    d,
                                    r: r2.sqrt(),
                                });
                            }
                        }
                    }
                }
            }
        }
        let mut rho = vec![0.0; n];
        for bond in &pairs {
            let weight = density(bond.r).0;
            rho[bond.i] += weight;
            if bond.i != bond.j {
                rho[bond.j] += weight;
            } else {
                // The opposite image is the other neighbor of this atom.
                rho[bond.i] += weight;
            }
        }
        let mut energy = 0.0;
        let mut fp = vec![0.0; n];
        for i in 0..n {
            let (value, slope) = embed(rho[i]);
            energy += value;
            fp[i] = slope;
        }
        let mut gradient = Array1::zeros(positions.len());
        let mut virial = [[0.0; 3]; 3];
        for bond in &pairs {
            let (v, dv) = pair(bond.r);
            let (_, drho) = density(bond.r);
            let inv_r = 1.0 / bond.r;
            if bond.i != bond.j {
                energy += v;
                let deriv = dv + (fp[bond.i] + fp[bond.j]) * drho;
                for c in 0..3 {
                    let force = deriv * bond.d[c] * inv_r;
                    gradient[3 * bond.i + c] -= force;
                    gradient[3 * bond.j + c] += force;
                }
                for (a, virial_row) in virial.iter_mut().enumerate() {
                    for (b, slot) in virial_row.iter_mut().enumerate() {
                        *slot += deriv * bond.d[a] * bond.d[b] * inv_r;
                    }
                }
            } else {
                // +s and -s are both neighbors. Their forces cancel; energy and virial add.
                energy += v;
                let deriv = dv + 2.0 * fp[bond.i] * drho;
                for (a, virial_row) in virial.iter_mut().enumerate() {
                    for (b, slot) in virial_row.iter_mut().enumerate() {
                        *slot += deriv * bond.d[a] * bond.d[b] * inv_r;
                    }
                }
            }
        }
        let volume = det(cell).abs();
        let mut stress = [[0.0; 3]; 3];
        for (a, virial_row) in virial.iter().enumerate() {
            for (b, virial_ab) in virial_row.iter().enumerate() {
                stress[a][b] = virial_ab / volume;
            }
        }
        (energy, gradient, stress)
    }

    pub fn positive_image(sx: i32, sy: i32, sz: i32) -> bool {
        sx > 0 || (sx == 0 && (sy > 0 || (sy == 0 && sz > 0)))
    }

    pub fn det(h: [[f64; 3]; 3]) -> f64 {
        h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1])
            - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0])
            + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0])
    }

    pub fn invert(h: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let d = det(h);
        let mut c = [[0.0; 3]; 3];
        c[0][0] = (h[1][1] * h[2][2] - h[1][2] * h[2][1]) / d;
        c[0][1] = (h[0][2] * h[2][1] - h[0][1] * h[2][2]) / d;
        c[0][2] = (h[0][1] * h[1][2] - h[0][2] * h[1][1]) / d;
        c[1][0] = (h[1][2] * h[2][0] - h[1][0] * h[2][2]) / d;
        c[1][1] = (h[0][0] * h[2][2] - h[0][2] * h[2][0]) / d;
        c[1][2] = (h[0][2] * h[1][0] - h[0][0] * h[1][2]) / d;
        c[2][0] = (h[1][0] * h[2][1] - h[1][1] * h[2][0]) / d;
        c[2][1] = (h[0][1] * h[2][0] - h[0][0] * h[2][1]) / d;
        c[2][2] = (h[0][0] * h[1][1] - h[0][1] * h[1][0]) / d;
        c
    }

    pub fn fcc(n: usize, a: f64) -> (Array1<f64>, [[f64; 3]; 3]) {
        let basis = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ];
        let mut values = Vec::new();
        for ix in 0..n {
            for iy in 0..n {
                for iz in 0..n {
                    for b in basis {
                        values.push((ix as f64 + b[0]) * a);
                        values.push((iy as f64 + b[1]) * a);
                        values.push((iz as f64 + b[2]) * a);
                    }
                }
            }
        }
        let length = n as f64 * a;
        (
            Array1::from(values),
            [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        )
    }

    /// Zero-pressure lattice parameter of the Mishin crystal, in Angstrom.
    ///
    /// These come from `rgflux::npt::npt_lattice` with the kinetic pressure
    /// included and the Berendsen barostat, one 4000 step run per temperature
    /// (2000 discarded), seed `17 T + 11`. That barostat is now
    /// `NptBarostat::Berendsen`. Regenerating with the default stochastic
    /// cell rescaling does not repeat these values. The command is
    /// `cargo test --release --test mishin_cu npt_lattice_table -- --ignored --nocapture`.
    ///
    /// Each entry is one run, so it carries the seed to seed scatter of a
    /// short run. At 600 K, eight seeds of that length gave a spread of
    /// 0.0006 A, and the reported standard error of each run (0.00004 to
    /// 0.00013 A) is below it because the blocking estimate had not reached a
    /// plateau. The mean of those eight runs and of four 40000 step runs
    /// differ by 0.00003 A with an uncertainty of 0.00023 A, so the run length
    /// leaves no bias that this comparison can resolve. `npt_lattice_run_length`
    /// repeats the measurement. Only the 500 K run passes the pressure screen
    /// at 4000 steps.
    ///
    /// STALE: the values recorded here before were 3.628311, 3.633713,
    /// 3.638666, 3.644160 and 3.649788 A at 300 to 700 K. They came from an
    /// integrator that left the kinetic pressure out of the barostat, so
    /// they are too small by 0.0036 to 0.0077 A. Every file under
    /// `benchmarks/` and `validation/` and every figure in the docs that was
    /// produced with them is stale until it is rerun.
    pub fn measured_lattice(temperature: f64) -> f64 {
        match temperature as i32 {
            300 => 3.631945,
            400 => 3.638168,
            500 => 3.643490,
            600 => 3.650947,
            700 => 3.657468,
            _ => 3.643490,
        }
    }

    pub fn eam_eval_fast(
        positions: ArrayView1<f64>,
        cell: [[f64; 3]; 3],
    ) -> (f64, Array1<f64>, [[f64; 3]; 3]) {
        if cell[0][1].abs()
            + cell[0][2].abs()
            + cell[1][0].abs()
            + cell[1][2].abs()
            + cell[2][0].abs()
            + cell[2][1].abs()
            > 1.0e-8
        {
            return eam_eval(positions, cell);
        }
        let n = positions.len() / 3;
        let pairs = image_pairs(positions, cell, false);
        accumulate_eam(n, positions.len(), &pairs, det(cell).abs())
    }

    /// Pairs within [`RC`] in an orthorhombic `cell`, in the order of a scan
    /// that tries every image shift of an atom against the bins around it.
    /// Unless `every_shift` is set, a neighbor is tried only at the shifts
    /// that bring each of its coordinate differences inside the cutoff: a
    /// rounded sum of squares is no smaller than any of its terms, so no other
    /// shift passes. A stable sort on the shift then restores the scan order,
    /// and the pairs are those of the full scan, bit for bit and in order. An
    /// atom whose shifts land in different bins, and a cell that needs more
    /// than one image, take the full scan.
    pub fn image_pairs(
        positions: ArrayView1<f64>,
        cell: [[f64; 3]; 3],
        every_shift: bool,
    ) -> Vec<Pair> {
        let n = positions.len() / 3;
        let lengths = [cell[0][0].abs(), cell[1][1].abs(), cell[2][2].abs()];
        let nimg = ((RC / lengths.into_iter().fold(f64::MAX, f64::min)).ceil() as i32).max(1);
        let nside = lengths.map(|length| ((length / RC).floor() as i32).max(1));
        let bins_n = (nside[0] * nside[1] * nside[2]) as usize;
        let mut bins = vec![Vec::new(); bins_n];
        let inv = invert(cell);
        let mut frac = vec![[0.0; 3]; n];
        for i in 0..n {
            let r = [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]];
            frac[i] = [
                r[0] * inv[0][0] + r[1] * inv[1][0] + r[2] * inv[2][0],
                r[0] * inv[0][1] + r[1] * inv[1][1] + r[2] * inv[2][1],
                r[0] * inv[0][2] + r[1] * inv[1][2] + r[2] * inv[2][2],
            ];
            bins[frac_bin(frac[i], nside)].push(i);
        }
        let cutoff2 = RC * RC;
        let mut pairs = Vec::new();
        let mut found = Vec::new();
        for i in 0..n {
            let origin = |shift: [i32; 3]| {
                frac_bin_ijk(
                    [0, 1, 2].map(|c| (frac[i][c] - shift[c] as f64).rem_euclid(1.0)),
                    nside,
                )
            };
            let centre = origin([0; 3]);
            if every_shift || nimg != 1 || origin([-1; 3]) != centre || origin([1; 3]) != centre {
                for sx in -nimg..=nimg {
                    for sy in -nimg..=nimg {
                        for sz in -nimg..=nimg {
                            for slot in neighbor_slots(origin([sx, sy, sz]), nside) {
                                for &j in &bins[slot] {
                                    if j < i || (j == i && !positive_image(sx, sy, sz)) {
                                        continue;
                                    }
                                    let shift = [
                                        sx as f64 * cell[0][0],
                                        sy as f64 * cell[1][1],
                                        sz as f64 * cell[2][2],
                                    ];
                                    let d = [
                                        positions[3 * j] + shift[0] - positions[3 * i],
                                        positions[3 * j + 1] + shift[1] - positions[3 * i + 1],
                                        positions[3 * j + 2] + shift[2] - positions[3 * i + 2],
                                    ];
                                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                                    if r2 > 1e-16 && r2 < cutoff2 {
                                        pairs.push(Pair {
                                            i,
                                            j,
                                            d,
                                            r: r2.sqrt(),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            for slot in neighbor_slots(centre, nside) {
                'neighbor: for &j in &bins[slot] {
                    if j < i {
                        continue;
                    }
                    let mut near = [[(0, 0.0); 3]; 3];
                    let mut count = [0; 3];
                    for (c, axis) in near.iter_mut().enumerate() {
                        for shift in -1..=1 {
                            let d = positions[3 * j + c] + shift as f64 * cell[c][c]
                                - positions[3 * i + c];
                            if d.abs() < RC {
                                axis[count[c]] = (shift, d);
                                count[c] += 1;
                            }
                        }
                        if count[c] == 0 {
                            continue 'neighbor;
                        }
                    }
                    for &(sx, dx) in &near[0][..count[0]] {
                        for &(sy, dy) in &near[1][..count[1]] {
                            for &(sz, dz) in &near[2][..count[2]] {
                                if j == i && !positive_image(sx, sy, sz) {
                                    continue;
                                }
                                let r2 = dx * dx + dy * dy + dz * dz;
                                if r2 > 1e-16 && r2 < cutoff2 {
                                    let pair = Pair {
                                        i,
                                        j,
                                        d: [dx, dy, dz],
                                        r: r2.sqrt(),
                                    };
                                    found.push((9 * sx + 3 * sy + sz, pair));
                                }
                            }
                        }
                    }
                }
            }
            found.sort_by_key(|&(shift, _)| shift);
            pairs.extend(found.drain(..).map(|(_, pair)| pair));
        }
        pairs
    }

    /// The bins at offsets `-1..=1` from `origin` along each axis, each once,
    /// in the order the offsets first reach them.
    pub fn neighbor_slots(origin: [i32; 3], nside: [i32; 3]) -> Vec<usize> {
        let mut slots = Vec::with_capacity(27);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let ix = (origin[0] + dx).rem_euclid(nside[0]);
                    let iy = (origin[1] + dy).rem_euclid(nside[1]);
                    let iz = (origin[2] + dz).rem_euclid(nside[2]);
                    let slot = ((ix * nside[1] + iy) * nside[2] + iz) as usize;
                    if !slots.contains(&slot) {
                        slots.push(slot);
                    }
                }
            }
        }
        slots
    }

    pub fn frac_bin(s: [f64; 3], nside: [i32; 3]) -> usize {
        let ijk = frac_bin_ijk(s, nside);
        ((ijk[0] * nside[1] + ijk[1]) * nside[2] + ijk[2]) as usize
    }

    pub fn frac_bin_ijk(s: [f64; 3], nside: [i32; 3]) -> [i32; 3] {
        [0, 1, 2].map(|c| {
            let scaled = s[c].rem_euclid(1.0) * nside[c] as f64;
            let mut bin = scaled.floor() as i32;
            if bin >= nside[c] {
                bin = nside[c] - 1;
            }
            if bin < 0 {
                bin = 0;
            }
            bin
        })
    }

    pub fn accumulate_eam(
        n: usize,
        n_coord: usize,
        pairs: &[Pair],
        volume: f64,
    ) -> (f64, Array1<f64>, [[f64; 3]; 3]) {
        let mut rho = vec![0.0; n];
        for bond in pairs {
            let weight = density(bond.r).0;
            rho[bond.i] += weight;
            if bond.i != bond.j {
                rho[bond.j] += weight;
            } else {
                rho[bond.i] += weight;
            }
        }
        let mut energy = 0.0;
        let mut fp = vec![0.0; n];
        for i in 0..n {
            let (value, slope) = embed(rho[i]);
            energy += value;
            fp[i] = slope;
        }
        let mut gradient = Array1::zeros(n_coord);
        let mut virial = [[0.0; 3]; 3];
        for bond in pairs {
            let (v, dv) = pair(bond.r);
            let (_, drho) = density(bond.r);
            let inv_r = 1.0 / bond.r;
            if bond.i != bond.j {
                energy += v;
                let deriv = dv + (fp[bond.i] + fp[bond.j]) * drho;
                for c in 0..3 {
                    let force = deriv * bond.d[c] * inv_r;
                    gradient[3 * bond.i + c] -= force;
                    gradient[3 * bond.j + c] += force;
                }
                for (a, virial_row) in virial.iter_mut().enumerate() {
                    for (b, slot) in virial_row.iter_mut().enumerate() {
                        *slot += deriv * bond.d[a] * bond.d[b] * inv_r;
                    }
                }
            } else {
                energy += v;
                let deriv = dv + 2.0 * fp[bond.i] * drho;
                for (a, virial_row) in virial.iter_mut().enumerate() {
                    for (b, slot) in virial_row.iter_mut().enumerate() {
                        *slot += deriv * bond.d[a] * bond.d[b] * inv_r;
                    }
                }
            }
        }
        let mut stress = [[0.0; 3]; 3];
        for (a, virial_row) in virial.iter().enumerate() {
            for (b, virial_ab) in virial_row.iter().enumerate() {
                stress[a][b] = virial_ab / volume;
            }
        }
        (energy, gradient, stress)
    }
}
