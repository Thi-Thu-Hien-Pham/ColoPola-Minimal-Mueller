import numpy as np
import pytest

from colopola_mm.physics.mueller import (
    ALL_MM_ELEMENTS,
    MM_INDEX,
    RAW_36_STATES,
    compute_mmt_maps,
    compute_mmt_scalar_parameters,
    compute_mueller_elements,
    lu_chipman_decompose_maps,
    load_sample_polarimetric_images,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_raw_states(shape=(4, 4), seed=0):
    """Generate a consistent dictionary of 36 raw states with float64 values."""
    rng = np.random.default_rng(seed)
    return {state: rng.random(shape).astype(np.float64) for state in RAW_36_STATES}


def _make_identity_norm():
    """4x4 identity Mueller matrix (fully polarizing, no depolarization)."""
    return np.eye(4, dtype=np.float64)


def _make_norm(mueller_4x4):
    """Normalize a 4x4 or (..., 4, 4) Mueller matrix by m11."""
    out = np.array(mueller_4x4, dtype=np.float64, copy=True)
    m11 = out[..., 0:1, 0:1]
    return np.where(m11 != 0.0, out / np.where(m11 != 0.0, m11, 1.0), out)


def _make_diattenuator_matrix(d1, d2, d3):
    """
    Construct a normalized diattenuator Mueller matrix with D = (d1, d2, d3).
    For a pure diattenuator: M[0,1:4] = D, M[1:4, 0] = D, M[1:4,1:4] = D*Diag(1-D^2)+... 
    Actually for a linear diattenuator about D vector with magnitude d:
      D_mat = diag(d0, d0*(1-d1^2)... ) -- simpler to use the known formula:
      M = D0 * [1, D^T; D, 1 - D*D + D^T D]  where D0 = 1 - d^2? 
    Let's use the standard form:
      m_D = D0 [ I_3 + (1 - D0)/d^2 * d d^T ]  with D0 = sqrt(1 - d^2), d = D/d, D = D_vec
      and M[0,:], M[:,0] handle coupling.
    For simplicity just build it via the formula used in the source code logic.
    """
    D = np.array([d1, d2, d3], dtype=np.float64)
    d_mag = np.linalg.norm(D)
    out = np.zeros((4, 4), dtype=np.float64)
    out[0, 0] = 1.0
    if d_mag < 1e-12:
        out[0, 1:4] = 0.0
        out[1:4, 0] = 0.0
        out[1:4, 1:4] = np.eye(3)
        return out
    d_hat = D / d_mag
    D_sq = d_mag ** 2
    m_D_scalar = np.sqrt(1.0 - D_sq)
    I3 = np.eye(3)
    outer = np.outer(d_hat, d_hat)
    M_sub = m_D_scalar * I3 + (1.0 - m_D_scalar) / D_sq * (d_mag ** 2) * outer
    # (1 - m_D_scalar)/D_sq * (d_mag^2) * outer = (1-m_D_scalar) * outer since d_mag^2/D_sq = 1
    M_sub = m_D_scalar * I3 + (1.0 - m_D_scalar) * outer
    out[0, 1:4] = D
    out[1:4, 0] = D
    out[1:4, 1:4] = M_sub
    return out


# ---------------------------------------------------------------------------
# Tests: constants / module data
# ---------------------------------------------------------------------------

def test_raw_36_states_complete_and_unique():
    assert len(RAW_36_STATES) == 36
    assert len(set(RAW_36_STATES)) == 36
    # verify the standard naming pattern
    bases = {"H", "L", "M", "P", "R", "V"}
    for s in RAW_36_STATES:
        assert len(s) == 2
        assert s[0] in bases
        assert s[1] in bases


def test_all_mm_elements_count_and_index():
    assert len(ALL_MM_ELEMENTS) == 15
    assert MM_INDEX == {elem: idx for idx, elem in enumerate(ALL_MM_ELEMENTS)}


# ---------------------------------------------------------------------------
# Tests: compute_mueller_elements
# ---------------------------------------------------------------------------

class TestComputeMuellerElements:
    def test_returns_16_arrays_correct_shape(self):
        m = _make_raw_states(shape=(3, 5))
        result = compute_mueller_elements(m)
        assert len(result) == 16
        for arr in result:
            assert arr.shape == (3, 5)
            assert arr.dtype == np.float64

    def test_m11_equals_sum_of_four_states(self):
        m = _make_raw_states(shape=(2, 2), seed=42)
        result = compute_mueller_elements(m)
        m11 = result[0]
        expected = m["HH"] + m["HV"] + m["VH"] + m["VV"]
        np.testing.assert_array_equal(m11, expected)

    def test_m12_signs(self):
        m = _make_raw_states(shape=(1, 1), seed=7)
        result = compute_mueller_elements(m)
        m12 = result[1]
        expected = m["HH"] + m["HV"] - m["VH"] - m["VV"]
        np.testing.assert_array_equal(m12, expected)

    def test_known_numeric_values(self):
        # Use all ones -> m11 = 4, m12 = 0, m22 = 0, m33 = 0, m44 = 0
        m = {state: np.ones((2, 2), dtype=np.float64) for state in RAW_36_STATES}
        result = compute_mueller_elements(m)
        assert result[0].min() == 4.0   # m11
        assert result[1].min() == 0.0   # m12
        assert result[5].min() == 0.0   # m22
        assert result[11].min() == 0.0  # m33
        assert result[15].min() == 0.0  # m44

    def test_missing_key_raises(self):
        m = _make_raw_states()
        del m["HH"]
        with pytest.raises(KeyError, match="HH"):
            compute_mueller_elements(m)

    def test_non_uniform_shapes_raise(self):
        m = _make_raw_states(shape=(3, 3))
        m["HH"] = np.ones((2, 2), dtype=np.float64)
        with pytest.raises((ValueError, TypeError)):
            compute_mueller_elements(m)


# ---------------------------------------------------------------------------
# Tests: compute_mmt_scalar_parameters
# ---------------------------------------------------------------------------

class TestMmtScalarParameters:
    def test_identity_gives_expected_values(self):
        M = _make_identity_norm()
        params = compute_mmt_scalar_parameters(M)
        # Identity: m22=1, m33=1, m44=1, off-diags=0
        # b = (1+1)/2 = 1
        # t = 0.5*sqrt((1-1)^2+(0+0)^2) = 0
        # A: denom = (2)^2+(0)^2+(0)^2 = 4; num = 2*2*sqrt(0+4)=4*2=8; A=8/4=2 -> clipped to 1
        # G: denom_g = 2*(0+1+1+0)^2 = 8; det=1; term=1-2/8=0.75; G=sqrt(0.75)=0.8660
        assert params["b_depolarization_factor"] == pytest.approx(1.0, abs=1e-4)
        assert params["t_magnitude_anisotropy"] == pytest.approx(0.0, abs=1e-4)
        assert params["Delta_depolarization_power"] == pytest.approx(0.0, abs=1e-4)
        expected_g = np.sqrt(1.0 - 2.0 / (2.0 * (0.0 + 1.0 + 1.0 + 0.0) ** 2))
        assert params["G_degree_anisotropy"] == pytest.approx(expected_g, abs=1e-4)

    def test_all_zero_subblock_gives_a_zero_g_zero(self):
        # If m22=m33=m23=m32=0 and m44=0, denom_a=0 -> A=0, denom_g=0 -> G=0
        M = np.zeros((4, 4), dtype=np.float64)
        M[0, 0] = 1.0
        params = compute_mmt_scalar_parameters(M)
        assert params["A_anisotropy"] == 0.0
        assert params["G_degree_anisotropy"] == 0.0

    def test_delta_bounded_in_0_to_1(self):
        rng = np.random.default_rng(123)
        for _ in range(20):
            M = _make_norm(rng.random((4, 4)))
            params = compute_mmt_scalar_parameters(M)
            assert 0.0 <= params["Delta_depolarization_power"] <= 1.0
            assert 0.0 <= params["A_anisotropy"] <= 1.0
            assert 0.0 <= params["G_degree_anisotropy"] <= 1.0

    def test_returns_rounded_floats(self):
        M = _make_identity_norm()
        params = compute_mmt_scalar_parameters(M)
        for k, v in params.items():
            assert isinstance(v, float)

    def test_symmetric_depolarizer(self):
        # Depolarizer: m22=m33=m44=0.5, off-diag=0
        M = np.zeros((4, 4), dtype=np.float64)
        M[0, 0] = 1.0
        M[1, 1] = 0.5
        M[2, 2] = 0.5
        M[3, 3] = 0.5
        params = compute_mmt_scalar_parameters(M)
        assert params["b_depolarization_factor"] == pytest.approx(0.5, abs=1e-4)
        assert params["t_magnitude_anisotropy"] == pytest.approx(0.0, abs=1e-4)
        # delta = 1 - (0.5+0.5+0.5)/3 = 0.5
        assert params["Delta_depolarization_power"] == pytest.approx(0.5, abs=1e-4)


# ---------------------------------------------------------------------------
# Tests: compute_mmt_maps
# ---------------------------------------------------------------------------

class TestMmtMaps:
    def test_identity_volume(self):
        N = 10
        M = np.tile(_make_identity_norm(), (N, 1, 1))
        M = M.reshape(N, 4, 4)
        maps = compute_mmt_maps(M)
        assert all(v.shape == (N,) for v in maps.values())
        np.testing.assert_allclose(maps["Delta"], 0.0, atol=1e-6)
        np.testing.assert_allclose(maps["b"], 1.0, atol=1e-6)
        np.testing.assert_allclose(maps["t"], 0.0, atol=1e-6)

    def test_2d_spatial(self):
        # Shape (H, W, 4, 4)
        H, W = 3, 4
        M = np.tile(_make_identity_norm(), (H, W, 1, 1))
        M = M.reshape(H, W, 4, 4)
        maps = compute_mmt_maps(M)
        for key in ("Delta", "b", "t", "A", "G"):
            assert maps[key].shape == (H, W)
            assert maps[key].dtype == np.float32

    def test_b_clipped_to_minus_1(self):
        # If m22=m33=-1.5 -> b = -1.5 -> clipped to -1
        M = np.zeros((1, 4, 4), dtype=np.float64)
        M[0, 0, 0] = 1.0
        M[0, 1, 1] = -1.5
        M[0, 2, 2] = -1.5
        maps = compute_mmt_maps(M)
        assert maps["b"][0] == -1.0

    def test_delta_in_bounded_range(self):
        rng = np.random.default_rng(5)
        N = 50
        M = _make_norm(rng.random((N, 4, 4)))
        maps = compute_mmt_maps(M)
        assert (maps["Delta"] >= 0.0).all()
        assert (maps["Delta"] <= 1.0).all()
        assert (maps["A"] >= 0.0).all()
        assert (maps["A"] <= 1.0).all()
        assert (maps["G"] >= 0.0).all()
        assert (maps["G"] <= 1.0).all()

    def test_t_nonnegative(self):
        rng = np.random.default_rng(9)
        N = 30
        M = _make_norm(rng.random((N, 4, 4)))
        maps = compute_mmt_maps(M)
        assert (maps["t"] >= 0.0).all()

    def test_zero_matrices_give_finite_outputs(self):
        M = np.zeros((1, 4, 4), dtype=np.float64)
        M[0, 0, 0] = 1.0
        maps = compute_mmt_maps(M)
        for key, v in maps.items():
            assert np.all(np.isfinite(v))


# ---------------------------------------------------------------------------
# Tests: lu_chipman_decompose_maps
# ---------------------------------------------------------------------------

class TestLuChipmanDecompose:
    def test_identity_matrix(self):
        M = _make_identity_norm()
        M = M.reshape(1, 4, 4)
        out = lu_chipman_decompose_maps(M)
        assert out["Delta_LC"].shape == (1,)
        assert out["R_LC"].shape == (1,)
        assert out["D_LC"].shape == (1,)
        assert out["unphysical_mask"].shape == (1,)
        # Identity: D=0, R=0, Delta_LC=0
        np.testing.assert_allclose(out["D_LC"], 0.0, atol=1e-6)
        np.testing.assert_allclose(out["R_LC"], 0.0, atol=1e-6)
        assert not out["unphysical_mask"].any()
        np.testing.assert_allclose(out["Delta_LC"], 0.0, atol=1e-6)

    def test_2d_spatial_shape(self):
        H, W = 3, 5
        M = np.tile(_make_identity_norm(), (H, W, 1, 1)).reshape(H, W, 4, 4)
        out = lu_chipman_decompose_maps(M)
        for key in ("Delta_LC", "R_LC", "D_LC", "unphysical_mask"):
            assert out[key].shape == (H, W)
        assert out["unphysical_mask"].dtype == np.bool_

    def test_diattenuator_diattenuation_magnitude(self):
        # A pure diattenuator with D = (0.5, 0.0, 0.0)
        M = _make_diattenuator_matrix(0.5, 0.0, 0.0)
        M = M.reshape(1, 4, 4)
        out = lu_chipman_decompose_maps(M)
        np.testing.assert_allclose(out["D_LC"][0], 0.5, atol=1e-4)
        # No depolarization for pure diattenuator
        np.testing.assert_allclose(out["Delta_LC"][0], 0.0, atol=1e-4)

    def test_unphysical_diattenuation_flagged(self):
        # Construct a matrix where ||D|| > 1 (unphysical)
        M = np.zeros((1, 4, 4), dtype=np.float64)
        M[0, 0, 0] = 1.0
        M[0, 0, 1] = 1.5  # D magnitude > 1
        out = lu_chipman_decompose_maps(M)
        assert out["unphysical_mask"].any()
        assert out["D_LC"][0] <= 1.0
        assert np.all(np.isfinite(out["Delta_LC"]))
        assert np.all(np.isfinite(out["R_LC"]))

    def test_unphysical_mask_boundary_0p999(self):
        # D = 0.998 -> not unphysical
        M1 = _make_diattenuator_matrix(0.998, 0.0, 0.0).reshape(1, 4, 4)
        out1 = lu_chipman_decompose_maps(M1)
        assert not out1["unphysical_mask"][0]

        # D = 1.0 -> unphysical
        M2 = np.zeros((1, 4, 4), dtype=np.float64)
        M2[0, 0, 0] = 1.0
        M2[0, 0, 1] = 1.0
        out2 = lu_chipman_decompose_maps(M2)
        assert out2["unphysical_mask"][0]

    def test_R_LC_bounded_0_to_pi(self):
        rng = np.random.default_rng(42)
        N = 50
        M = _make_norm(rng.random((N, 4, 4)))
        out = lu_chipman_decompose_maps(M)
        assert (out["R_LC"] >= 0.0).all()
        assert (out["R_LC"] <= np.pi + 1e-6).all()

    def test_delta_lc_bounded_0_to_1(self):
        rng = np.random.default_rng(99)
        N = 50
        M = _make_norm(rng.random((N, 4, 4)))
        out = lu_chipman_decompose_maps(M)
        assert (out["Delta_LC"] >= 0.0).all()
        assert (out["Delta_LC"] <= 1.0).all()

    def test_all_outputs_finite_for_random(self):
        rng = np.random.default_rng(1234)
        N = 30
        M = _make_norm(rng.random((N, 4, 4)))
        out = lu_chipman_decompose_maps(M)
        for key in ("Delta_LC", "R_LC", "D_LC"):
            assert np.all(np.isfinite(out[key]))

    def test_dtypes(self):
        M = _make_identity_norm().reshape(1, 4, 4)
        out = lu_chipman_decompose_maps(M)
        assert out["Delta_LC"].dtype == np.float32
        assert out["R_LC"].dtype == np.float32
        assert out["D_LC"].dtype == np.float32
        assert out["unphysical_mask"].dtype == np.bool_


# ---------------------------------------------------------------------------
# Tests: load_sample_polarimetric_images
# ---------------------------------------------------------------------------

class TestLoadSamplePolarimetricImages:
    @pytest.fixture
    def tmp_folder(self, tmp_path):
        """Create a folder with 36 valid PNG images."""
        import cv2

        for state in RAW_36_STATES:
            img = np.random.randint(0, 255, (4, 4, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / f"{state}.png"), img)
        return tmp_path

    def test_loads_all_36(self, tmp_folder):
        m = load_sample_polarimetric_images(str(tmp_folder))
        assert set(m.keys()) == set(RAW_36_STATES)
        for v in m.values():
            assert v.dtype == np.float64
            assert v.shape == (4, 4)

    def test_missing_file_raises(self, tmp_folder):
        import os

        os.remove(str(tmp_folder / "HH.png"))
        with pytest.raises(FileNotFoundError, match="HH"):
            load_sample_polarimetric_images(str(tmp_folder))

    def test_unreadable_image_raises(self, tmp_folder):
        # Write a file with .png extension but invalid content
        with open(tmp_folder / "VV.png", "wb") as f:
            f.write(b"not_an_image")
        with pytest.raises(ValueError, match="VV.png"):
            load_sample_polarimetric_images(str(tmp_folder))

    def test_nonexistent_folder(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_sample_polarimetric_images(str(tmp_path / "no_such_dir"))


# ---------------------------------------------------------------------------
# Tests: integration / consistency
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_mueller_elements_from_raw_to_norm_to_scalar(self):
        m = _make_raw_states(shape=(4, 4), seed=99)
        mueller_list = compute_mueller_elements(m)
        mueller = np.array(mueller_list).mean(axis=(1, 2)).reshape(4, 4)
        M_norm = _make_norm(mueller)
        params = compute_mmt_scalar_parameters(M_norm)
        assert len(params) == 5
        for v in params.values():
            assert np.isfinite(v)

    def test_mmt_maps_matches_scalar_on_single_pixel(self):
        rng = np.random.default_rng(77)
        M4x4 = _make_norm(rng.random((4, 4)))
        Mvol = M4x4.reshape(1, 4, 4)

        scalar = compute_mmt_scalar_parameters(M4x4)
        maps = compute_mmt_maps(Mvol)

        assert maps["b"][0] == pytest.approx(scalar["b_depolarization_factor"], abs=1e-3)
        assert maps["t"][0] == pytest.approx(scalar["t_magnitude_anisotropy"], abs=1e-3)
        assert maps["Delta"][0] == pytest.approx(scalar["Delta_depolarization_power"], abs=1e-3)

    def test_lc_decompose_roundtrip_shape(self):
        rng = np.random.default_rng(55)
        H, W = 2, 3
        M = _make_norm(rng.random((H * W, 4, 4)))
        M = M.reshape(H, W, 4, 4)
        out = lu_chipman_decompose_maps(M)
        assert out["Delta_LC"].shape == (H, W)
        assert out["R_LC"].shape == (H, W)
        assert out["D_LC"].shape == (H, W)
        assert out["unphysical_mask"].shape == (H, W)
