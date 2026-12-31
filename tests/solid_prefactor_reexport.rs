//! `rgflux::solid_prefactor` is the `rgsaddle` module of the same name.

use std::any::TypeId;

#[test]
fn solid_prefactor_types_are_rgsaddle_types() {
    assert_eq!(
        TypeId::of::<rgflux::solid_prefactor::JointHessian>(),
        TypeId::of::<rgsaddle::solid_prefactor::JointHessian>(),
    );
    assert_eq!(
        TypeId::of::<rgflux::solid_prefactor::JointHessianConfig>(),
        TypeId::of::<rgsaddle::solid_prefactor::JointHessianConfig>(),
    );
    assert_eq!(
        TypeId::of::<rgflux::solid_prefactor::JointVineyard>(),
        TypeId::of::<rgsaddle::solid_prefactor::JointVineyard>(),
    );
    assert_eq!(
        TypeId::of::<rgflux::solid_prefactor::JointVineyardConfig>(),
        TypeId::of::<rgsaddle::solid_prefactor::JointVineyardConfig>(),
    );
}
