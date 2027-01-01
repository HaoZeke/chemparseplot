# Blueprint: landfold free energy surface (FES) observation identities

Goal: every observation-choice equation in the howto has a Lea-tagged
statement and a Lean 4 declaration that `lake build` accepts.

## Assembly

| Status | Lean declarations | Equation |
| --- | --- | --- |
| done | `clip_of_low`, `clip_of_high` | Eq. clip |
| done | `clip_erases_tail_contrast` | Eq. tail |
| done | `clip_not_injective_on_tail` | Eq. tail-inj |
| done | `below_ceiling_of_tail` | Eq. cut |
| done | `lerp_const` | helper |
| done | `clipped_tail_lerp_is_ceiling` | Eq. lerp-ceil |
| done | `drop_ceiling_keeps_contrast` | Eq. cut-keep |
| done | `kernel_symmetric`, `kernel_diag_nonneg` | Eq. kernel |
| done | `representer_interpolates`, `representer_interpolates_one` | Eq. interp |
| done | `representer_linear`, `representer_smul`, `representer_unique_one` | Eq. linear |
| done | `gram_adjugate`, `adjugate_gram` | Eq. gram-adj |
| done | `obs_linear` | Eq. obs-linear |
| done | `gram_unique` | Eq. unique-two |
| done | `kernel2_det_pos` | Eq. spd-two |

Org statements live in `../org/supplement.org`. Validate with
`python3 ../scripts/validate_lea.py`.
