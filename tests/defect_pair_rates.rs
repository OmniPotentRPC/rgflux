//! Direction labels, a symmetric toward/away control, and the catalogue document.

use ndarray::{Array1, ArrayView1};
use rgflux::defect_pair::{
    DefectPairConfig, DirectionClass, HopTemplate, PairSetup, RateCatalogue, RateEntry,
    classify_separation, defect_pair_rates, pair_separation,
};
use rgsaddle::{
    BandConfig, CiConfig, IndexCheck, MinModeConfig, PointSurface, SaddleError, SolidDimerConfig,
};

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/common/fcc_dumbbell.rs"
));

#[test]
fn separation_change_picks_the_direction() {
    assert_eq!(
        classify_separation(4.0, 3.0, 0.05).expect("toward"),
        DirectionClass::Toward
    );
    assert_eq!(
        classify_separation(4.0, 5.2, 0.05).expect("away"),
        DirectionClass::Away
    );
    assert_eq!(
        classify_separation(4.0, 4.02, 0.05).expect("flat"),
        DirectionClass::Tangential
    );
    assert!(classify_separation(1.0, f64::NAN, 0.1).is_err());
}

#[test]
fn pair_separation_uses_the_minimum_image() {
    let mut positions = Array1::zeros(6);
    positions[0] = 0.2;
    positions[3] = 9.6;
    let cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let separation = pair_separation(positions.view(), cell, [0.0, 0.0, 0.0], &[1]).expect("r");
    assert!((separation - 0.4).abs() < 1e-9, "{separation}");
}

struct Cosine;

impl PointSurface for Cosine {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let phase = std::f64::consts::TAU * x[0];
        let energy = 0.25 * (1.0 - phase.cos()) + x[1] * x[1] + x[2] * x[2];
        let mut gradient = Array1::zeros(3);
        gradient[0] = 0.25 * std::f64::consts::TAU * phase.sin();
        gradient[1] = 2.0 * x[1];
        gradient[2] = 2.0 * x[2];
        Ok((energy, gradient))
    }
}

fn control_config() -> DefectPairConfig {
    let search = MinModeConfig::default()
        .with_force_tol(1.0e-4)
        .with_max_move(0.04)
        .with_dr(1.0e-3)
        .with_max_rotations(8);
    DefectPairConfig::default()
        .with_dimer(SolidDimerConfig::frozen(search).with_index_check(IndexCheck::first_order()))
        .with_band(
            BandConfig::default()
                .with_force_tol(1.0e-3)
                .with_max_move(0.05)
                .with_time_step(0.05)
                .with_climbing(CiConfig::always())
                .with_min_mode(None)
                .with_autoneb(None)
                .with_zoom(None),
        )
        .with_images(5)
        .with_max_dimer_steps(40)
        .with_max_band_steps(30)
        .with_relax(
            rgsaddle::RelaxConfig::default()
                .with_method(rgmin::Method::Ode12r)
                .with_force_tol(1.0e-4)
                .with_initial_step(0.05)
                .with_max_atom_move(0.05),
        )
        .with_seed_fraction(0.35)
        .with_push(0.2)
        .with_connect_rmsd(0.15)
        .with_direction_tol(0.05)
        .with_pafi(
            rgflux::pafi::cartesian::PafiConfig::default()
                .with_thermalize(20)
                .with_stride(2)
                .with_samples(40)
                .with_blocks(4)
                .with_time_step(0.01)
                .with_mobility(1.0)
                .with_seed(5)
                .with_fix_com(false)
                .with_retain(8),
        )
        .with_shooting(
            rgflux::kappa::surface::ShootingConfig::default()
                .with_friction(0.0)
                .with_time_step(0.01)
                .with_steps(30)
                .with_record_every(10)
                .with_shots(24)
                .with_blocks(4)
                .with_seed(9)
                .with_plateau_record(1),
        )
        .with_temperatures(vec![0.05])
        .with_boltzmann(1.0)
        .with_mass(1.0)
        .with_angular_scale(1.0)
        .with_harmonic_step(1.0e-4)
        .with_planes(17)
}

#[test]
fn cosine_pafi_barrier_is_one_half() {
    let frames: Vec<Array1<f64>> = (0..9)
        .map(|i| {
            let x = 5.0 - 0.5 * i as f64 / 8.0;
            Array1::from_vec(vec![x, 0.0, 0.0])
        })
        .collect();
    let path = rgsaddle::ArcPath::from_positions(&frames).unwrap();
    let config = rgflux::pafi::cartesian::PafiConfig::default()
        .with_thermal(0.05)
        .with_thermalize(2)
        .with_stride(1)
        .with_samples(4)
        .with_blocks(2)
        .with_time_step(0.01)
        .with_fix_com(false)
        .with_retain(1)
        .with_seed(1);
    let (profile, _) =
        rgflux::pafi::cartesian::pafi_profile(&Cosine, &path, &path.arcs(), &config).unwrap();
    assert!((profile.barrier - 0.5).abs() < 0.03, "{}", profile.barrier);
}

#[test]
fn a_symmetric_control_has_equal_toward_and_away_rates() {
    let cell = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let setup = PairSetup {
        positions: Array1::from_vec(vec![5.0, 0.0, 0.0]),
        cell,
        fixed: [0.0, 0.0, 0.0],
        mobile: vec![0],
        shell: "control".into(),
        cell_repeats: 0,
        hops: vec![
            HopTemplate {
                name: "translate".into(),
                product: Array1::from_vec(vec![4.0, 0.0, 0.0]),
                saddle: None,
                mode: None,
                orientation: String::new(),
                final_state: String::new(),
            },
            HopTemplate {
                name: "translate".into(),
                product: Array1::from_vec(vec![6.0, 0.0, 0.0]),
                saddle: None,
                mode: None,
                orientation: String::new(),
                final_state: String::new(),
            },
        ],
    };
    let catalogue = defect_pair_rates(&Cosine, &setup, &control_config()).expect("rates");
    assert_eq!(catalogue.entries.len(), 2);
    let toward = &catalogue.entries[0];
    let away = &catalogue.entries[1];
    assert_eq!(toward.direction, DirectionClass::Toward);
    assert_eq!(away.direction, DirectionClass::Away);
    assert!(
        toward.connected && toward.index1,
        "toward {:?}",
        toward.outcome
    );
    assert!(away.connected && away.index1, "away {:?}", away.outcome);
    let barrier = 0.5;
    for entry in [&toward, &away] {
        let d_e0 = entry.d_e0;
        let d_f = entry.d_f.expect("dF");
        assert!((d_e0 - barrier).abs() < 0.02, "dE0 {d_e0}");
        assert!(
            (d_f - barrier).abs() < 0.05,
            "dF {d_f} ± {} dE0 {} nu {:?} vineyard {:?} harm {:?}",
            entry.d_f_error.unwrap(),
            entry.d_e0,
            entry.nu,
            entry.vineyard,
            entry.d_f_harmonic
        );
        let kappa = entry.kappa.expect("kappa");
        assert!((kappa - 1.0).abs() < 0.05, "kappa {kappa}");
    }
    let ratio = toward.rate.expect("toward rate") / away.rate.expect("away rate");
    assert!(
        (ratio - 1.0).abs() < 0.2,
        "toward/away {ratio} dF {} {}",
        toward.d_f.unwrap(),
        away.d_f.unwrap()
    );
}

#[test]
fn the_catalogue_round_trips() {
    let entry = RateEntry {
        shell: "4.42".into(),
        direction: DirectionClass::Tangential,
        hop: "rotate".into(),
        temperature: 300.0,
        cell_repeats: 10,
        n_atoms: 4000,
        separation_before: 4.42,
        separation_after: 4.42,
        outcome: rgflux::defect_pair::HopOutcome::Rated,
        connected: true,
        index1: true,
        band_converged: true,
        reactant_energy: -1.5,
        product_energy: -1.4,
        saddle_energy: -1.2,
        d_e0: 0.3,
        d_f: Some(0.27),
        d_f_error: Some(0.01),
        d_f_harmonic: Some(0.29),
        nu: Some(1.2e12),
        vineyard: Some(1.1e12),
        kappa: Some(0.8),
        kappa_error: Some(0.05),
        harmonic_rate: Some(1.0e7),
        rate: Some(2.0e7),
        zero_t: Some(0.3),
        band_force: 0.004,
        pafi_samples: 80,
        pafi_evaluations: 400,
        saddle_stress: [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3]],
        saddle_dipole: [[-1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, -3.0]],
        negative_eigenvalue: Some(-0.4),
        orientation: "100".into(),
        final_state: "010-at-neighbor".into(),
    };
    let catalogue = RateCatalogue {
        entries: vec![entry],
    };
    let parsed = RateCatalogue::from_json(&catalogue.to_json()).expect("parse");
    let back = &parsed.entries[0];
    assert_eq!(back.shell, "4.42");
    assert_eq!(back.direction, DirectionClass::Tangential);
    assert_eq!(back.hop, "rotate");
    assert_eq!(back.cell_repeats, 10);
    assert_eq!(back.n_atoms, 4000);
    assert!(back.connected && back.index1 && back.band_converged);
    assert!((back.d_e0 - 0.3).abs() < 1e-12);
    assert!((back.d_f.unwrap() - 0.27).abs() < 1e-12);
    assert!((back.d_f_error.unwrap() - 0.01).abs() < 1e-12);
    assert!((back.kappa.unwrap() - 0.8).abs() < 1e-12);
    assert!((back.rate.unwrap() - 2.0e7).abs() < 1.0);
    assert!((back.zero_t.unwrap() - 0.3).abs() < 1e-12);
    assert!((back.band_force - 0.004).abs() < 1e-12);
    assert_eq!(back.pafi_samples, 80);
    assert_eq!(back.pafi_evaluations, 400);
    assert_eq!(back.orientation, "100");
    assert_eq!(back.final_state, "010-at-neighbor");
    assert!((back.saddle_dipole[1][1] + 2.0).abs() < 1e-12);
    assert!((back.negative_eigenvalue.unwrap() + 0.4).abs() < 1e-12);
}

#[test]
fn kinetic_volume_counts_return_from_the_outer_shell() {
    let sites = vec![
        rgflux::defect_pair::VolumeSite {
            id: "inner".into(),
            count: 6.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("recombined".into(), 9.0), ("outer".into(), 1.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "outer".into(),
            count: 12.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("inner".into(), 1.0), ("escaped".into(), 1.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "nearest".into(),
            count: 12.0,
            outcome: rgflux::defect_pair::SiteOutcome::Spontaneous,
            rates: Vec::new(),
        },
    ];
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("volume");
    let inner = 0.9 / 0.95;
    let outer = 0.45 / 0.95;
    let expected = 12.0 + 6.0 * inner + 12.0 * outer;
    assert!(
        (volume.total_sites - expected).abs() < 1.0e-9,
        "{}",
        volume.total_sites
    );
    assert!((volume.spontaneous_sites - 12.0).abs() < 1.0e-12);
    assert!((volume.volume - expected).abs() < 1.0e-9);
    let nearest = volume
        .placements
        .iter()
        .find(|site| site.id == "nearest")
        .expect("spontaneous site is kept");
    assert_eq!(
        nearest.outcome,
        rgflux::defect_pair::SiteOutcome::Spontaneous
    );
    assert!((nearest.probability - 1.0).abs() < 1.0e-12);
    assert_eq!(nearest.outcome.as_str(), "spontaneous");
    assert!(rgflux::defect_pair::capture_is_spontaneous(true, None));
    assert!(rgflux::defect_pair::capture_is_spontaneous(
        false,
        Some(-0.0028)
    ));
    assert!(rgflux::defect_pair::capture_is_spontaneous(
        false,
        Some(0.001)
    ));
    assert!(!rgflux::defect_pair::capture_is_spontaneous(
        false,
        Some(0.0064)
    ));
}

#[test]
fn free_migration_return_raises_the_capture_probability() {
    let bare = vec![rgflux::defect_pair::VolumeSite {
        id: "boundary".into(),
        count: 10.0,
        outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
        rates: vec![("recombined".into(), 9.0), ("escaped".into(), 1.0)],
    }];
    let without = rgflux::defect_pair::kinetic_recombination_volume(&bare, 1.0).expect("bare");
    assert!((without.total_sites - 9.0).abs() < 1.0e-9);
    let embedded = rgflux::defect_pair::embed_free_migration(
        &bare,
        &rgflux::defect_pair::FreeMigration {
            boundary: "boundary".into(),
            outward_rate: 1.0,
            return_probability: 0.5,
            return_count: 4.0,
        },
    )
    .expect("embed");
    let with = rgflux::defect_pair::kinetic_recombination_volume(&embedded, 1.0).expect("embedded");
    // P_b = 0.9 / 0.95, P_layer = 0.5 P_b, volume = 10 P_b + 4 P_layer.
    let probability = 0.9 / 0.95;
    let expected = 10.0 * probability + 4.0 * 0.5 * probability;
    assert!(
        (with.total_sites - expected).abs() < 1.0e-9,
        "{}",
        with.total_sites
    );
    assert!(with.total_sites > without.total_sites);
}

#[test]
fn a_hop_into_a_spontaneous_shell_is_capture() {
    // The neighbor shell recombines on relaxation. A hop onto it is capture,
    // not an escape under an unknown name.
    let sites = vec![
        rgflux::defect_pair::VolumeSite {
            id: "outer".into(),
            count: 8.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("touch".into(), 2.0), ("escaped".into(), 2.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "touch".into(),
            count: 6.0,
            outcome: rgflux::defect_pair::SiteOutcome::Spontaneous,
            rates: Vec::new(),
        },
    ];
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 2.0).expect("volume");
    let outer = volume
        .placements
        .iter()
        .find(|site| site.id == "outer")
        .expect("outer");
    assert!(
        (outer.probability - 0.5).abs() < 1.0e-12,
        "{}",
        outer.probability
    );
    assert!((volume.spontaneous_sites - 6.0).abs() < 1.0e-12);
    assert!(
        (volume.kinetic_sites - 4.0).abs() < 1.0e-12,
        "{}",
        volume.kinetic_sites
    );
    assert!((volume.volume - 20.0).abs() < 1.0e-12, "{}", volume.volume);
}

/// Absorbing chain on three sites.
///
/// Site 1 hops to recombination at rate 3 and to site 2 at rate 1.
/// Site 2 hops to site 1 and to site 3 at rate 1 each.
/// Site 3 hops to site 2 at rate 1 and escapes at rate 2.
///
/// The capture probabilities `u` solve
///
/// `u1 = 3/4 + (1/4) u2`,
/// `u2 = (1/2) u1 + (1/2) u3`,
/// `u3 = (1/3) u2`,
///
/// so `u = (15/17, 9/17, 3/17)`.
fn chain_sites() -> Vec<rgflux::defect_pair::VolumeSite> {
    vec![
        rgflux::defect_pair::VolumeSite {
            id: "s1".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("recombined".into(), 3.0), ("s2".into(), 1.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "s2".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("s1".into(), 1.0), ("s3".into(), 1.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "s3".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("s2".into(), 1.0), ("escaped".into(), 2.0)],
        },
    ]
}

fn probability(volume: &rgflux::defect_pair::RecombinationVolume, id: &str) -> f64 {
    volume
        .placements
        .iter()
        .find(|site| site.id == id)
        .expect(id)
        .probability
}

#[test]
fn the_chain_matches_the_closed_form() {
    let volume =
        rgflux::defect_pair::kinetic_recombination_volume(&chain_sites(), 1.0).expect("volume");
    let exact = [15.0 / 17.0, 9.0 / 17.0, 3.0 / 17.0];
    for (id, expected) in [("s1", exact[0]), ("s2", exact[1]), ("s3", exact[2])] {
        let got = probability(&volume, id);
        assert!((got - expected).abs() < 1.0e-12, "{id} {got} {expected}");
    }
    let sites = exact.iter().sum::<f64>();
    assert!((volume.kinetic_sites - sites).abs() < 1.0e-12);
    assert!((volume.total_sites - sites).abs() < 1.0e-12);
}

#[test]
fn the_chain_matches_kinetic_monte_carlo() {
    let sites = chain_sites();
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("volume");
    let mut rng = 0x5eed_u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (rng >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    };
    let trajectories = 20_000usize;
    for (start, id) in [(0usize, "s1"), (1, "s2"), (2, "s3")] {
        let mut captured = 0usize;
        for _ in 0..trajectories {
            let mut state = start;
            for _step in 0..10_000 {
                let (rates, total) = match state {
                    0 => ([(3.0, true, None), (1.0, false, Some(1))], 4.0),
                    1 => ([(1.0, false, Some(0)), (1.0, false, Some(2))], 2.0),
                    _ => ([(1.0, false, Some(1)), (2.0, false, None)], 3.0),
                };
                let draw = next() * total;
                let mut cumulative = 0.0;
                let mut done = None;
                for (rate, capture, next_state) in rates {
                    cumulative += rate;
                    if draw <= cumulative {
                        if capture {
                            captured += 1;
                            done = Some(true);
                        } else if let Some(next_state) = next_state {
                            state = next_state;
                            done = Some(false);
                        } else {
                            done = Some(true);
                        }
                        break;
                    }
                }
                if done == Some(true) {
                    break;
                }
            }
        }
        let frequency = captured as f64 / trajectories as f64;
        let exact = probability(&volume, id);
        let sigma = (exact * (1.0 - exact) / trajectories as f64).sqrt();
        assert!(
            (frequency - exact).abs() < 4.0 * sigma.max(1.0e-3),
            "{id} kmc {frequency} chain {exact} sigma {sigma}"
        );
    }
}

#[test]
fn the_return_layer_matches_its_two_state_solution() {
    let bare = vec![rgflux::defect_pair::VolumeSite {
        id: "boundary".into(),
        count: 1.0,
        outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
        rates: vec![("recombined".into(), 1.0), ("escaped".into(), 1.0)],
    }];
    let rho = rgflux::defect_pair::spherical_return_probability(2.0, 2.0).expect("rho");
    assert!((rho - 0.5).abs() < 1.0e-15);
    let embedded = rgflux::defect_pair::embed_free_migration(
        &bare,
        &rgflux::defect_pair::FreeMigration {
            boundary: "boundary".into(),
            outward_rate: 1.0,
            return_probability: rho,
            return_count: 2.0,
        },
    )
    .expect("embed");
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&embedded, 1.0).expect("volume");
    // u_L = ρ u_B, u_B = 1/2 + (1/2) u_L, so u_B = 2/3 and u_L = 1/3.
    assert!((probability(&volume, "boundary") - 2.0 / 3.0).abs() < 1.0e-12);
    assert!((probability(&volume, rgflux::defect_pair::FREE_CRYSTAL) - 1.0 / 3.0).abs() < 1.0e-12);
    assert!((volume.total_sites - (2.0 / 3.0 + 2.0 / 3.0)).abs() < 1.0e-12);
}

#[test]
fn repeated_site_ids_are_rejected() {
    let sites = vec![
        rgflux::defect_pair::VolumeSite {
            id: "same".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("escaped".into(), 1.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "same".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("escaped".into(), 1.0)],
        },
    ];
    assert!(rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).is_err());
}

#[test]
fn the_product_normal_points_from_reactant_to_product() {
    let frames = vec![
        Array1::from_vec(vec![0.0, 0.0, 0.0]),
        Array1::from_vec(vec![1.0, 0.0, 0.0]),
        Array1::from_vec(vec![1.0, 1.0, 0.0]),
    ];
    let path = rgsaddle::ArcPath::from_positions(&frames).expect("path");
    let normal = rgflux::defect_pair::product_tangent(&path, 0.5).expect("normal");
    assert!(normal[0] > 0.9, "{normal:?}");
    assert!(normal[1].abs() < 1.0e-9, "{normal:?}");
    let end = path.bounds().1;
    let last = rgflux::defect_pair::product_tangent(&path, end).expect("last");
    assert!(last[1] > 0.9, "{last:?}");
}

#[test]
fn mean_absorption_time_of_one_hop_is_the_inverse_rate() {
    let sites = vec![rgflux::defect_pair::VolumeSite {
        id: "only".into(),
        count: 4.0,
        outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
        rates: vec![("recombined".into(), 2.0)],
    }];
    let time = rgflux::defect_pair::mean_absorption_time(&sites).expect("time");
    assert!((time - 0.5).abs() < 1.0e-9, "{time}");
}

fn kinetic(id: &str, rates: &[(&str, f64)]) -> rgflux::defect_pair::VolumeSite {
    rgflux::defect_pair::VolumeSite {
        id: id.into(),
        count: 1.0,
        outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
        rates: rates
            .iter()
            .map(|&(destination, rate)| (destination.to_string(), rate))
            .collect(),
    }
}

#[test]
fn a_slow_network_is_not_singular() {
    // The unit of the rates is free, so no absolute size is too small.
    let sites = [kinetic("only", &[("recombined", 1.0e-20)])];
    let time = rgflux::defect_pair::mean_absorption_time(&sites).expect("time");
    assert!((time / 1.0e20 - 1.0).abs() < 1.0e-15, "{time:e}");
}

#[test]
fn a_deep_pair_of_shells_keeps_its_slow_exits() {
    // Two shells exchange at 1e13 and leave with 2e-4 into recombination and
    // 1e-4 into escape: the exits share the pair two to one.
    let (f, capture, escape) = (1.0e13, 2.0e-4, 1.0e-4);
    let sites = [
        kinetic("near", &[("far", f), ("recombined", capture)]),
        kinetic("far", &[("near", f), ("escaped", escape)]),
    ];
    let delta = f * (capture + escape) + capture * escape;
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("volume");
    for (id, exact) in [
        ("near", capture * (f + escape) / delta),
        ("far", capture * f / delta),
    ] {
        let got = probability(&volume, id);
        assert!((got / exact - 1.0).abs() < 1.0e-14, "{id} {got} {exact}");
    }
    let time = rgflux::defect_pair::mean_absorption_time(&sites).expect("time");
    let exact = (2.0 * f + 0.5 * (capture + escape)) / delta;
    assert!((time / exact - 1.0).abs() < 1.0e-14, "{time} {exact}");
}

#[test]
fn a_hop_within_a_shell_changes_nothing() {
    let mut sites = chain_sites();
    let plain = rgflux::defect_pair::mean_absorption_time(&sites).expect("time");
    sites[1].rates.push(("s2".into(), 1.0e6));
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("volume");
    assert!((probability(&volume, "s2") - 9.0 / 17.0).abs() < 1.0e-15);
    let time = rgflux::defect_pair::mean_absorption_time(&sites).expect("time");
    assert_eq!(time, plain);
}

#[test]
fn a_shell_without_a_way_out_is_named() {
    // a and b only exchange, and c can fall into them.
    let sites = [
        kinetic("c", &[("a", 1.0), ("escaped", 1.0)]),
        kinetic("a", &[("b", 1.0)]),
        kinetic("b", &[("a", 2.0)]),
    ];
    let error = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect_err("trap");
    assert!(error.to_string().contains("site c"), "{error}");
    rgflux::defect_pair::mean_absorption_time(&sites).expect_err("trap");
    // Hops within the shell are no way out either.
    let sites = [kinetic("alone", &[("alone", 1.0)])];
    let error = rgflux::defect_pair::mean_absorption_time(&sites).expect_err("no exit");
    assert!(error.to_string().contains("no outgoing rate"), "{error}");
    let sites = [kinetic("bad", &[("recombined", -1.0)])];
    rgflux::defect_pair::mean_absorption_time(&sites).expect_err("negative rate");
}

fn fcc_neighbors(a: f64) -> Vec<[f64; 3]> {
    let mut hops = Vec::new();
    for sx in [0.5, -0.5] {
        for sy in [0.5, -0.5] {
            hops.push([sx * a, sy * a, 0.0]);
            hops.push([sx * a, 0.0, sy * a]);
            hops.push([0.0, sx * a, sy * a]);
        }
    }
    hops
}

fn axis_name(axis: [f64; 3]) -> &'static str {
    if axis[0].abs() > 0.5 {
        "100"
    } else if axis[1].abs() > 0.5 {
        "010"
    } else {
        "001"
    }
}

#[test]
fn a_100_dumbbell_translates_on_eight_channels_and_rotates() {
    let hops = fcc_neighbors(1.0);
    let axis = [0.0, 0.0, 1.0];
    let mut targets = Vec::new();
    for hop in &hops {
        if let Some(next) = dumbbell_translation_axis(axis, *hop) {
            let back = dumbbell_translation_axis(next, [-hop[0], -hop[1], -hop[2]])
                .expect("the reverse hop is a translation");
            assert_eq!(axis_name(back), "001", "{hop:?} -> {next:?} -> {back:?}");
            assert_ne!(axis_name(next), "001");
            targets.push(axis_name(next));
        }
    }
    assert_eq!(targets.len(), 8, "{targets:?}");
    assert_eq!(targets.iter().filter(|label| **label == "100").count(), 4);
    assert_eq!(targets.iter().filter(|label| **label == "010").count(), 4);
    // The four hops in the plane normal to the axis are not this saddle.
    assert_eq!(hops.len() - targets.len(), 4);
}

#[test]
fn along_line_and_oblique_hops_are_disjoint_and_balance() {
    // Two FCC sites, one nearest-neighbor step apart. Each direction is
    // either along the vacancy line or oblique, never both, and the raw
    // hop counts satisfy n_i w_ij = n_j w_ji.
    let a = 2.0_f64;
    let origin = [0.0, 0.0, 0.0];
    let neighbor = [a * 0.5, 0.0, a * 0.5];
    let hop = [
        neighbor[0] - origin[0],
        neighbor[1] - origin[1],
        neighbor[2] - origin[2],
    ];
    let back = [-hop[0], -hop[1], -hop[2]];
    let axis = [0.0, 0.0, 1.0];
    let forward = dumbbell_translation_axis(axis, hop).expect("forward");
    let reverse_axis = dumbbell_translation_axis(forward, back).expect("reverse");
    assert_eq!(axis_name(reverse_axis), "001");
    let r0 = 0.0;
    let r1 = (neighbor[0] * neighbor[0] + neighbor[2] * neighbor[2]).sqrt();
    let hop_len = (hop[0] * hop[0] + hop[2] * hop[2]).sqrt();
    let radial = (r1 - r0).abs() >= 0.5 * hop_len;
    let oblique = (r1 - r0).abs() < 0.5 * hop_len;
    assert!(radial ^ oblique);
    // Equal multiplicities, one hop each way, common rate 3.
    // The away barrier is four times the free rate; both directions take it.
    let factor =
        rgflux::defect_pair::shell_pair_factor(rgflux::defect_pair::DirectionClass::Away, 4.0, 1.0);
    let reverse = rgflux::defect_pair::shell_pair_factor(
        rgflux::defect_pair::DirectionClass::Toward,
        1.0,
        4.0,
    );
    assert!((factor - 4.0).abs() < 1.0e-12);
    assert!((reverse - factor).abs() < 1.0e-12, "{reverse}");
    let count = 2.0;
    assert!((count * factor - count * reverse).abs() < 1.0e-12);
    // Link rate 4 both ways, capture 1 on the near site, escape 4 on the far
    // site. u_near = (4/5) u_far + 1/5, u_far = (4/8) u_near, so u = (1/3, 1/6).
    let sites = vec![
        rgflux::defect_pair::VolumeSite {
            id: "near-001".into(),
            count,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("far-100".into(), 4.0), ("recombined".into(), 1.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "far-100".into(),
            count,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("near-001".into(), 4.0), ("escaped".into(), 4.0)],
        },
    ];
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("volume");
    // u_n = 4/5 u_f + 1/5, u_f = 4/8 u_n. => u_n = 1/3, u_f = 1/6.
    let near = probability(&volume, "near-001");
    let far = probability(&volume, "far-100");
    assert!((near - 1.0 / 3.0).abs() < 1.0e-12, "{near}");
    assert!((far - 1.0 / 6.0).abs() < 1.0e-12, "{far}");
    assert!((volume.kinetic_sites - count * (near + far)).abs() < 1.0e-12);
}

#[test]
fn rotation_is_two_saddles_between_orientation_states() {
    // One shell, two axes, multiplicity 1 each. Two <110> saddles into the
    // other axis, each of rate 1, so the edge is 2. Capture and escape are 2.
    // u_x = (2/4) u_y + 2/4, u_y = (2/4) u_x => u_x = 2/3, u_y = 1/3.
    let sites = vec![
        rgflux::defect_pair::VolumeSite {
            id: "shell-100".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("shell-010".into(), 2.0), ("recombined".into(), 2.0)],
        },
        rgflux::defect_pair::VolumeSite {
            id: "shell-010".into(),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates: vec![("shell-100".into(), 2.0), ("escaped".into(), 2.0)],
        },
    ];
    let volume = rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("volume");
    assert!((probability(&volume, "shell-100") - 2.0 / 3.0).abs() < 1.0e-12);
    assert!((probability(&volume, "shell-010") - 1.0 / 3.0).abs() < 1.0e-12);
    assert!((volume.kinetic_sites - 1.0).abs() < 1.0e-12);
}

#[test]
fn the_spontaneous_count_follows_the_census() {
    // A hard-coded 34 would give the same total on both lattices. The share
    // is the shell multiplicity of each orientation the census marks.
    let hot = spontaneous_share(&[(12.0, true), (12.0, false), (6.0, true)]);
    let cold = spontaneous_share(&[(12.0, true), (12.0, true), (6.0, false)]);
    assert!((hot - 6.0).abs() < 1.0e-12, "{hot}");
    assert!((cold - 8.0).abs() < 1.0e-12, "{cold}");
    assert!((hot - cold).abs() > 1.0);
}

#[test]
fn eight_channels_set_the_diffusivity_and_rotation_does_not() {
    let lattice = 3.6_f64;
    let channel = 2.0e10_f64;
    let quiet = dumbbell_diffusivity(lattice, channel, 0.0).expect("D");
    let spinning = dumbbell_diffusivity(lattice, channel, 5.0e12).expect("D");
    let expected = (2.0 / 3.0) * channel * lattice * lattice;
    assert!(
        (quiet - expected).abs() / expected < 1.0e-12,
        "{quiet} {expected}"
    );
    assert!((spinning - quiet).abs() / quiet < 1.0e-12, "{spinning}");
    // Twelve neighbor channels at the same jump length would be 3/2 of this.
    let twelve = 1.5 * expected;
    assert!((quiet - twelve).abs() / twelve > 0.2);
}

#[test]
fn the_channel_rate_inverts_the_dumbbell_diffusivity() {
    let lattice = 3.643_f64;
    let channel = 3.0e11_f64;
    let diffusivity = dumbbell_diffusivity(lattice, channel, 0.0).expect("D");
    let back = dumbbell_channel_rate(lattice, diffusivity).expect("rate");
    assert!(
        (back - channel).abs() / channel < 1.0e-12,
        "{back} {channel}"
    );
    let alpha = 2.0 / 3.0;
    let direct = diffusivity / (alpha * lattice * lattice);
    assert!((back - direct).abs() / direct < 1.0e-12, "{back} {direct}");
    assert!(dumbbell_channel_rate(0.0, diffusivity).is_err());
    assert!(dumbbell_channel_rate(lattice, -1.0).is_err());
}

#[test]
fn the_channel_rate_reproduces_the_published_600_k_volume() {
    // Mwungeli, Liu, and Demkowicz, Phys. Rev. Materials 9, 023601 (2025):
    // Fig. 1 fits log(n/N) = -0.00173 t (t in ps) for 8788 atoms at 600 K, and
    // Table 1 lists a = 3.649 Å, D_i = 0.728 Å²/ps, and V_iv = 186 ± 14 Ω.
    let (lattice, diffusivity, slope) = (3.649_f64, 0.728_f64, 0.00173_f64);
    let omega = lattice.powi(3) / 4.0;
    let rate = slope * 8788.0 * omega;
    let channel = dumbbell_channel_rate(lattice, diffusivity).expect("rate");
    let volume = rgflux::defect_pair::volume_from_frequency(rate, channel).expect("volume") / omega;
    assert!((volume - 185.4).abs() < 0.05, "{volume}");
    assert!((volume - 186.0).abs() < 14.0, "{volume}");
    // With α inverted, k a² / (α D_i), the same fit gives 1/α² = 9/4 of that.
    let inverted = rate * lattice * lattice / ((2.0 / 3.0) * diffusivity) / omega;
    assert!(
        (inverted / volume - 2.25).abs() < 1.0e-9,
        "{inverted} {volume}"
    );
    assert!((inverted - 186.0).abs() > 14.0 * 10.0, "{inverted}");
}

#[test]
fn the_smoluchowski_radius_does_not_grow_when_the_return_layer_does() {
    let radius = 5.0_f64;
    let jump = 1.0_f64;
    let distance = radius + jump;
    let back = rgflux::defect_pair::spherical_return_probability(radius, jump).expect("return");
    let core = vec![rgflux::defect_pair::VolumeSite {
        id: "boundary".into(),
        count: 20.0,
        outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
        rates: vec![("recombined".into(), 1.0e6), ("escaped".into(), 1.0)],
    }];
    let mut volumes = Vec::new();
    let mut radii = Vec::new();
    for count in [1.0_f64, 80.0] {
        let embedded = rgflux::defect_pair::embed_free_migration(
            &core,
            &rgflux::defect_pair::FreeMigration {
                boundary: "boundary".into(),
                outward_rate: 1.0,
                return_probability: back,
                return_count: count,
            },
        )
        .expect("embed");
        let volume =
            rgflux::defect_pair::kinetic_recombination_volume(&embedded, 1.0).expect("volume");
        let layer = volume
            .placements
            .iter()
            .find(|site| site.id == rgflux::defect_pair::FREE_CRYSTAL)
            .expect("layer");
        let r_eff = rgflux::defect_pair::effective_capture_radius(layer.probability, distance)
            .expect("radius");
        volumes.push(volume.total_sites);
        radii.push(r_eff);
    }
    assert!((volumes[1] - volumes[0]).abs() > 1.0, "{volumes:?}");
    assert!((radii[0] - radius).abs() < 1.0e-3, "{}", radii[0]);
    assert!((radii[1] - radii[0]).abs() < 1.0e-9, "{radii:?}");
    let rate = rgflux::defect_pair::smoluchowski_rate(1.5, radii[0]).expect("rate");
    let migration = dumbbell_channel_rate(4.0, 1.5).expect("rate");
    let volume = rgflux::defect_pair::volume_from_frequency(rate, migration).expect("volume");
    let atomic = 4.0_f64.powi(3) / 4.0;
    let per_atom = volume / atomic;
    // 4π R D / ν over a³/4 with ν = D / (α a²) is 16 π α R / a.
    let closed = 16.0 * std::f64::consts::PI * (2.0 / 3.0) * radius / 4.0;
    assert!(
        (per_atom - closed).abs() / closed < 1.0e-4,
        "{per_atom} {closed}"
    );
}

#[test]
fn pure_diffusion_onto_an_absorbing_sphere_returns_that_radius() {
    let absorber = 4.0_f64;
    for outer in [8.0_f64, 12.0, 16.0] {
        let (sites, landings) = absorbing_sphere(absorber, outer);
        let embedded =
            rgflux::defect_pair::embed_sphere_return(&sites, outer, &landings).expect("embed");
        let volume =
            rgflux::defect_pair::kinetic_recombination_volume(&embedded, 1.0).expect("volume");
        let boundary = probability(&volume, &format!("{outer:.0}"));
        let radius =
            rgflux::defect_pair::effective_capture_radius(boundary, outer).expect("radius");
        assert!(
            (radius - absorber).abs() < 1.0e-8,
            "outer {outer}: {radius} != {absorber}"
        );
        // The same outward hops, absorbed instead of returned, shrink the radius,
        // and the shrinkage gets worse as the cutoff moves out.
        let leaked =
            rgflux::defect_pair::kinetic_recombination_volume(&sites, 1.0).expect("leaked");
        let leaked_radius = rgflux::defect_pair::effective_capture_radius(
            probability(&leaked, &format!("{outer:.0}")),
            outer,
        )
        .expect("leaked radius");
        assert!(
            leaked_radius < absorber * 0.5,
            "outer {outer}: leak {leaked_radius}"
        );
    }
}

#[test]
fn a_vanishing_interaction_is_the_free_diffusion_radius() {
    let inner = 4.0_f64;
    let thermal = 0.025_f64;
    let zero = |_radius: f64| 0.0;
    let radius = rgflux::defect_pair::debye_radius(inner, thermal, zero).expect("radius");
    assert!((radius - inner).abs() < 1.0e-9, "{radius}");
    for distance in [4.0, 6.0, 10.0, 25.0] {
        let hit = rgflux::defect_pair::debye_hit_probability(inner, distance, thermal, zero)
            .expect("hit");
        let free = if distance <= inner {
            1.0
        } else {
            inner / distance
        };
        assert!((hit - free).abs() < 1.0e-8, "{distance} {hit} {free}");
    }
    let matched =
        rgflux::defect_pair::debye_matched_radius(3.5, 9.0, thermal, zero).expect("matched");
    assert!((matched - 3.5).abs() < 1.0e-8, "{matched}");
}

#[test]
fn a_coulomb_interaction_matches_the_debye_closed_form() {
    let inner = 2.0_f64;
    let thermal = 0.5_f64;
    let alpha = 2.0_f64;
    let attractive = |radius: f64| -alpha / radius;
    let radius = rgflux::defect_pair::debye_radius(inner, thermal, attractive).expect("radius");
    let onsager = alpha / thermal;
    let closed = onsager / (1.0 - (-onsager / inner).exp());
    assert!(
        (radius - closed).abs() / closed < 1.0e-6,
        "{radius} {closed}"
    );
    assert!(radius > inner);
    let repulsive = rgflux::defect_pair::debye_radius(inner, thermal, |radius| alpha / radius)
        .expect("repulsive");
    let closed_repulsive = onsager / ((onsager / inner).exp() - 1.0);
    assert!(
        (repulsive - closed_repulsive).abs() / closed_repulsive < 1.0e-6,
        "{repulsive} {closed_repulsive}"
    );
    assert!(repulsive < inner);
}

fn absorbing_sphere(
    absorber: f64,
    outer: f64,
) -> (
    Vec<rgflux::defect_pair::VolumeSite>,
    Vec<rgflux::defect_pair::SphereLanding>,
) {
    let mut sites = vec![rgflux::defect_pair::VolumeSite {
        id: format!("{absorber:.0}"),
        count: 1.0,
        outcome: rgflux::defect_pair::SiteOutcome::Spontaneous,
        rates: Vec::new(),
    }];
    let mut landings = Vec::new();
    let first = absorber as i32 + 1;
    let last = outer as i32;
    for n in first..=last {
        let inward = (n - 1) as f64;
        let outward = (n + 1) as f64;
        let mut rates = vec![(format!("{}", n - 1), inward)];
        if n == last {
            // Leaving the sphere is an absorbing loss until the return layer is added.
            rates.push(("escaped".into(), outward));
            landings.push(rgflux::defect_pair::SphereLanding {
                source: format!("{n}"),
                boundary: format!("{n}"),
                rate: outward,
                distance: (n + 1) as f64,
            });
        } else {
            rates.push((format!("{}", n + 1), outward));
        }
        sites.push(rgflux::defect_pair::VolumeSite {
            id: format!("{n}"),
            count: 1.0,
            outcome: rgflux::defect_pair::SiteOutcome::Kinetic,
            rates,
        });
    }
    (sites, landings)
}

fn spontaneous_share(rows: &[(f64, bool)]) -> f64 {
    rows.iter()
        .map(|(count, spontaneous)| if *spontaneous { count / 3.0 } else { 0.0 })
        .sum()
}

fn erfc(x: f64) -> f64 {
    rgsafemath_core::erfc_certified(x)
}

#[test]
fn a_periodic_sink_mean_time_is_the_felderhof_deutch_trapping_rate() {
    let (radius, length): (f64, f64) = (3.0, 20.0);
    let phi = 4.0 / 3.0 * std::f64::consts::PI * (radius / length).powi(3);
    let series = 1.0 / (1.0 - 1.7601 * phi.cbrt() + phi - 1.5593 * phi * phi);
    let free = 4.0 * std::f64::consts::PI * radius;
    let fine = rgflux::defect_pair::periodic_sink_rate(radius, length, 0.5).unwrap();
    let coarse = rgflux::defect_pair::periodic_sink_rate(radius, length, 1.0).unwrap();
    assert!(
        (fine.mean_time / free / series - 1.0).abs() < 0.005,
        "{fine:?} {series}"
    );
    assert!(
        (coarse.decay / fine.decay - 1.0).abs() < 0.005,
        "{coarse:?} {fine:?}"
    );
    assert!(free < fine.decay && fine.decay < fine.mean_time, "{fine:?}");
}

#[test]
fn a_periodic_sink_starts_as_the_free_smoluchowski_sphere() {
    let (radius, length): (f64, f64) = (3.0, 20.0);
    let times = [0.5, 1.0, 2.0, 4.0];
    let starts = [[6.0, 0.0, 0.0], [0.0, 4.5, 1.0], [-5.0, 0.0, 0.0]];
    let survival =
        rgflux::defect_pair::periodic_sink_survival(radius, length, 0.5, &starts, &times).unwrap();
    for (start, series) in starts.iter().zip(&survival.at_starts) {
        let r0 = start.iter().map(|v| v * v).sum::<f64>().sqrt();
        for (s, value) in times.iter().zip(series) {
            let free = 1.0 - radius / r0 * erfc((r0 - radius) / (2.0 * s.sqrt()));
            assert!(
                (value - free).abs() < 0.01,
                "r0 {r0} s {s}: {value} against {free}"
            );
        }
    }
    let inside = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3) / length.powi(3);
    assert!((survival.cell_mean[0] - (1.0 - inside)).abs() < 0.05);
}

#[test]
#[allow(clippy::needless_range_loop)]
fn the_capture_likelihood_recovers_the_radius_of_simulated_walkers() {
    let (radius, length, diffusivity, interval, window): (f64, f64, f64, f64, f64) =
        (3.0, 20.0, 1.0, 0.25, 30.0);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut normal = move || {
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let (u1, u2) = (uniform(), uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let starts = [
        [5.0, 0.0, 0.0],
        [0.0, 4.0, 4.0],
        [3.0, 4.0, 5.0],
        [7.0, 7.0, 0.0],
    ];
    let step = 1.0e-3;
    let sigma = (2.0 * diffusivity * step).sqrt();
    let per_sample = (interval / step).round() as usize;
    let mut records = Vec::new();
    for start in starts {
        for _ in 0..150 {
            let mut x = start;
            let mut record = rgflux::defect_pair::CaptureRecord {
                start,
                time: window,
                captured: false,
            };
            'walk: for sample in 1..=(window / interval).round() as usize {
                for _ in 0..per_sample {
                    for axis in 0..3 {
                        x[axis] += sigma * normal();
                    }
                    let r2: f64 = x
                        .iter()
                        .map(|v| (v - length * (v / length).round()).powi(2))
                        .sum();
                    if r2 <= radius * radius {
                        record.time = sample as f64 * interval;
                        record.captured = true;
                        break 'walk;
                    }
                }
            }
            records.push(record);
        }
    }
    let radii: Vec<f64> = (0..=16).map(|i| 2.0 + 0.125 * i as f64).collect();
    let scores: Vec<f64> = radii
        .iter()
        .map(|&r| {
            rgflux::defect_pair::periodic_capture_log_likelihood(
                r,
                length,
                0.5,
                interval,
                &[diffusivity],
                &records,
            )
            .unwrap()[0]
                .iter()
                .sum::<f64>()
        })
        .collect();
    let best = (0..radii.len())
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap();
    assert!(
        (radii[best] - radius).abs() <= 0.25,
        "best {} scores {scores:?}",
        radii[best]
    );
}

#[test]
fn unit_kappa_reproduces_network_numbers_bit_for_bit() {
    use rgflux::defect_pair::{SiteOutcome, VolumeSite, kinetic_recombination_volume};
    use rgflux::pair_network::transmitted_pafi_rate;
    let original = vec![
        VolumeSite {
            id: "inner".into(),
            count: 6.0,
            outcome: SiteOutcome::Kinetic,
            rates: vec![("recombined".into(), 9.0), ("outer".into(), 1.0)],
        },
        VolumeSite {
            id: "outer".into(),
            count: 12.0,
            outcome: SiteOutcome::Kinetic,
            rates: vec![("inner".into(), 1.0), ("escaped".into(), 1.0)],
        },
        VolumeSite {
            id: "nearest".into(),
            count: 12.0,
            outcome: SiteOutcome::Spontaneous,
            rates: Vec::new(),
        },
    ];
    let corrected: Vec<VolumeSite> = original
        .iter()
        .map(|site| VolumeSite {
            id: site.id.clone(),
            count: site.count,
            outcome: site.outcome,
            rates: site
                .rates
                .iter()
                .map(|(target, rate)| {
                    let (rate, error) = transmitted_pafi_rate(*rate, 0.25, 1.0, 0.0).unwrap();
                    assert_eq!(error.to_bits(), 0.25_f64.to_bits());
                    (target.clone(), rate)
                })
                .collect(),
        })
        .collect();
    for (before, after) in original.iter().zip(&corrected) {
        for ((_, before), (_, after)) in before.rates.iter().zip(&after.rates) {
            assert_eq!(before.to_bits(), after.to_bits());
        }
    }
    let before = kinetic_recombination_volume(&original, 1.0).unwrap();
    let after = kinetic_recombination_volume(&corrected, 1.0).unwrap();
    assert_eq!(before.volume.to_bits(), after.volume.to_bits());
    assert_eq!(before.total_sites.to_bits(), after.total_sites.to_bits());
    for (before, after) in before.placements.iter().zip(&after.placements) {
        assert_eq!(before.probability.to_bits(), after.probability.to_bits());
    }

    let (rate, error) = transmitted_pafi_rate(4.0, 0.3, 0.5, 0.1).unwrap();
    assert_eq!(rate, 2.0);
    assert!((error - 0.3_f64.hypot(0.2)).abs() < 1.0e-15);
}
