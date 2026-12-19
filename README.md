# مكتبة colabfold_kernels للغة APL

مكتبة colabfold_kernels للغة APL. كلمات عربية للغة APL تلف حزمة Python الحقيقية `colabfold_kernels`.

## التثبيت

```
عمار مكتبة تحميل colabfold_kernels
```

أو من داخل مشروعك:

```apl
استورد colabfold_kernels
```

## الاستخدام

المكتبة بتلف حزمة Python اسمها `colabfold_kernels`، فلازم تكون متسطبة:

```
pip install colabfold-kernels
```

## الكلمات اللي بتضيفها

**178 عنصراً عربياً** (الدوال: 153، الثوابت: 25).

| الكلمة | تقابل في Python | النوع |
|---|---|---|
| `كولاب_فولد_باكيد_اتن_اتينتيون_فيا` | `colabfold_kernels.packed_attn.attention_via` | دالة |
| `كولاب_فولد_باكيد_اتن_انحياز_ستريد` | `colabfold_kernels.packed_attn.bias_stride` | دالة |
| `كولاب_فولد_باكيد_اتن_اوتبوت_بروجيكتيون` | `colabfold_kernels.packed_attn.output_projection` | دالة |
| `كولاب_فولد_باكيد_اتن_اوتبوت_بروجيكتيون_سوبورتيد` | `colabfold_kernels.packed_attn.output_projection_supported` | دالة |
| `كولاب_فولد_باكيد_اتن_اوتبوت_بروجيكتيون_لن` | `colabfold_kernels.packed_attn.output_projection_ln` | دالة |
| `كولاب_فولد_باكيد_اتن_باكيد_اتينتيون` | `colabfold_kernels.packed_attn.packed_attention` | دالة |
| `كولاب_فولد_باكيد_اتن_بروجيكتيون_سوبورتيد` | `colabfold_kernels.packed_attn.projection_supported` | دالة |
| `كولاب_فولد_باكيد_اتن_تريم_ليميتس` | `colabfold_kernels.packed_attn.trim_limits` | دالة |
| `كولاب_فولد_باكيد_اتن_ريف_اوتبوت_بروجيكتيون` | `colabfold_kernels.packed_attn.ref_output_projection` | دالة |
| `كولاب_فولد_باكيد_اتن_ريف_اوتبوت_بروجيكتيون_لن` | `colabfold_kernels.packed_attn.ref_output_projection_ln` | دالة |
| `كولاب_فولد_باكيد_اتن_ريف_باكيد_اتينتيون` | `colabfold_kernels.packed_attn.ref_packed_attention` | دالة |
| `كولاب_فولد_باكيد_اتن_ريف_تريميد` | `colabfold_kernels.packed_attn.ref_trimmed` | دالة |
| `كولاب_فولد_باكيد_اتن_ريف_لن_بروجيكتيون` | `colabfold_kernels.packed_attn.ref_ln_projection` | دالة |
| `كولاب_فولد_باكيد_اتن_سلاب_روس` | `colabfold_kernels.packed_attn.slab_rows` | دالة |
| `كولاب_فولد_باكيد_اتن_سلاب_فهرس` | `colabfold_kernels.packed_attn.slab_index` | دالة |
| `كولاب_فولد_باكيد_اتن_قسّم_كماسك` | `colabfold_kernels.packed_attn.split_kmask` | دالة |
| `كولاب_فولد_باكيد_اتن_لن_بروجيكتيون` | `colabfold_kernels.packed_attn.ln_projection` | دالة |
| `كولاب_فولد_باكيد_اتن_لن_بروجيكتيون_سوبورتيد` | `colabfold_kernels.packed_attn.ln_projection_supported` | دالة |
| `كولاب_فولد_باكيد_اتن_مفتاح_ليد` | `colabfold_kernels.packed_attn.key_lead` | دالة |
| `كولاب_فولد_باكيد_اتن_مفتاح_ليميتس` | `colabfold_kernels.packed_attn.key_limits` | دالة |
| `كولاب_فولد_باكيد_اتن_ونسبليت_كف` | `colabfold_kernels.packed_attn.unsplit_kv` | دالة |
| `كولاب_فولد_ترانسيتيون_تانه_سيجمويد` | `colabfold_kernels.transition.tanh_sigmoid` | دالة |
| `كولاب_فولد_ترانسيتيون_جلو_سوبورتيد` | `colabfold_kernels.transition.glu_supported` | دالة |
| `كولاب_فولد_ترانسيتيون_ريف_ترانسيتيون` | `colabfold_kernels.transition.ref_transition` | دالة |
| `كولاب_فولد_ترانسيتيون_ريف_ترانسيتيون_لن` | `colabfold_kernels.transition.ref_transition_ln` | دالة |
| `كولاب_فولد_ترانسيتيون_ريف_جلو_ترانسيتيون` | `colabfold_kernels.transition.ref_glu_transition` | دالة |
| `كولاب_فولد_ترانسيتيون_ريف_قسّم_ترانسيتيون` | `colabfold_kernels.transition.ref_split_transition` | دالة |
| `كولاب_فولد_ترانسيتيون_ريف_قسّم_ترانسيتيون_لن` | `colabfold_kernels.transition.ref_split_transition_ln` | دالة |
| `كولاب_فولد_ترانسيتيون_ريف_لن` | `colabfold_kernels.transition.ref_ln` | دالة |
| `كولاب_فولد_ترانسيتيون_سوبورتيد` | `colabfold_kernels.transition.supported` | دالة |
| `كولاب_فولد_ترانسيتيون_سويش` | `colabfold_kernels.transition.swish` | دالة |
| `كولاب_فولد_ترانسيتيون_سيجمويد` | `colabfold_kernels.transition.sigmoid` | دالة |
| `كولاب_فولد_ترانسيتيون_فاست` | `colabfold_kernels.transition.fast` | دالة |
| `كولاب_فولد_ترانسيتيون_فوسيد_ترانسيتيون` | `colabfold_kernels.transition.fused_transition` | دالة |
| `كولاب_فولد_ترانسيتيون_قسّم_ترانسيتيون` | `colabfold_kernels.transition.split_transition` | دالة |
| `كولاب_فولد_ترانسيتيون_قسّم_ترانسيتيون_لن` | `colabfold_kernels.transition.split_transition_ln` | دالة |
| `كولاب_فولد_ترانسيتيون_قسّم_سوبورتيد` | `colabfold_kernels.transition.split_supported` | دالة |
| `كولاب_فولد_ترانسيتيون_لن_روس` | `colabfold_kernels.transition.ln_rows` | دالة |
| `كولاب_فولد_ترانسيتيون_ونليس_بادينج` | `colabfold_kernels.transition.unless_padding` | دالة |
| `كولاب_فولد_ترانسيتيون_يميتس_لن` | `colabfold_kernels.transition.emits_ln` | دالة |
| `كولاب_فولد_تري_فلاش_بالاس_اتينتيون` | `colabfold_kernels.tri_flash.pallas_attention` | دالة |
| `كولاب_فولد_تري_فلاش_ريف_اتن` | `colabfold_kernels.tri_flash.ref_attn` | دالة |
| `كولاب_فولد_تري_فلاش_سوب_يكسب_2_ه` | `colabfold_kernels.tri_flash.sub_exp2_h` | دالة |
| `كولاب_فولد_تري_فلاش_فب_8_سوبورتيد` | `colabfold_kernels.tri_flash.fp8_supported` | دالة |
| `كولاب_فولد_تري_فلاش_ي_4_م_3` | `colabfold_kernels.tri_flash.e4m3` | دالة |
| `كولاب_فولد_تري_فلاش_يكسب_2` | `colabfold_kernels.tri_flash.exp2` | دالة |
| `كولاب_فولد_تري_مول_بالاس_لير_نورم` | `colabfold_kernels.tri_mul.pallas_layer_norm` | دالة |
| `كولاب_فولد_تري_مول_تدفق_سوبورتيد` | `colabfold_kernels.tri_mul.stream_supported` | دالة |
| `كولاب_فولد_تري_مول_تريمول_يبيلوجوي` | `colabfold_kernels.tri_mul.trimul_epilogue` | دالة |
| `كولاب_فولد_تري_مول_تريمول_يبيلوجوي_لن` | `colabfold_kernels.tri_mul.trimul_epilogue_ln` | دالة |
| `كولاب_فولد_تري_مول_تيليد_سوبورتيد` | `colabfold_kernels.tri_mul.tiled_supported` | دالة |
| `كولاب_فولد_تري_مول_جاتيد_دوال_بروج` | `colabfold_kernels.tri_mul.gated_dual_proj` | دالة |
| `كولاب_فولد_تري_مول_ريف_تريمول_يبيلوجوي` | `colabfold_kernels.tri_mul.ref_trimul_epilogue` | دالة |
| `كولاب_فولد_تري_مول_ريف_تريمول_يبيلوجوي_لن` | `colabfold_kernels.tri_mul.ref_trimul_epilogue_ln` | دالة |
| `كولاب_فولد_تري_مول_ريف_جدب` | `colabfold_kernels.tri_mul.ref_gdp` | دالة |
| `كولاب_فولد_تري_مول_ريف_لن_جدب` | `colabfold_kernels.tri_mul.ref_ln_gdp` | دالة |
| `كولاب_فولد_تري_مول_ريف_لير_نورم` | `colabfold_kernels.tri_mul.ref_layer_norm` | دالة |
| `كولاب_فولد_تري_مول_لن_جاتيد_دوال_بروج` | `colabfold_kernels.tri_mul.ln_gated_dual_proj` | دالة |
| `كولاب_فولد_تري_مول_يبيلوجوي_سوبورتيد` | `colabfold_kernels.tri_mul.epilogue_supported` | دالة |
| `كولاب_فولد_جرادس_ديفيرينتيابل_جاتيد_دوال_بروج` | `colabfold_kernels.grads.differentiable_gated_dual_proj` | دالة |
| `كولاب_فولد_جرادس_ديفيرينتيابل_فيا` | `colabfold_kernels.grads.differentiable_via` | دالة |
| `كولاب_فولد_جرادس_ديفيرينتيابل_لير_نورم` | `colabfold_kernels.grads.differentiable_layer_norm` | دالة |
| `كولاب_فولد_ديفوسيون_ارتش` | `colabfold_kernels.diffusion.arch` | دالة |
| `كولاب_فولد_ديفوسيون_افيلابل` | `colabfold_kernels.diffusion.available` | دالة |
| `كولاب_فولد_ديفوسيون_ستشيدول` | `colabfold_kernels.diffusion.schedule` | دالة |
| `كولاب_فولد_ديفوسيون_سوبورتس` | `colabfold_kernels.diffusion.supports` | دالة |
| `كولاب_فولد_ديفوسيون_عينة` | `colabfold_kernels.diffusion.sample` | دالة |
| `كولاب_فولد_ديفوسيون_وفيريد` | `colabfold_kernels.diffusion.override` | دالة |
| `كولاب_فولد_ديفوسيون_ينستال` | `colabfold_kernels.diffusion.install` | دالة |
| `كولاب_فولد_ديفيك_امبير_ور_نيوير` | `colabfold_kernels.device.ampere_or_newer` | دالة |
| `كولاب_فولد_ديفيك_ديسباتش` | `colabfold_kernels.device.dispatch` | دالة |
| `كولاب_فولد_ديفيك_شاريد_ميموري_حد` | `colabfold_kernels.device.shared_memory_limit` | دالة |
| `كولاب_فولد_ديفيك_كومبوت_كابابيليتي` | `colabfold_kernels.device.compute_capability` | دالة |
| `كولاب_فولد_ديفيك_مسا_لن_سلسلة` | `colabfold_kernels.device.msa_ln_chain` | دالة |
| `كولاب_فولد_ريجكاب_ميتاداتا` | `colabfold_kernels.regcap.metadata` | دالة |
| `كولاب_فولد_ريجكاب_ينستال` | `colabfold_kernels.regcap.install` | دالة |
| `كولاب_فولد_سمال_ترانسيتيون` | `colabfold_kernels.small.transition` | دالة |
| `كولاب_فولد_سمال_ريف_لن_لينير` | `colabfold_kernels.small.ref_ln_linear` | دالة |
| `كولاب_فولد_سمال_ريف_لينير_أضف` | `colabfold_kernels.small.ref_linear_add` | دالة |
| `كولاب_فولد_سمال_سوبورتيد` | `colabfold_kernels.small.supported` | دالة |
| `كولاب_فولد_سمال_لن_لينير` | `colabfold_kernels.small.ln_linear` | دالة |
| `كولاب_فولد_سمال_لينير_أضف` | `colabfold_kernels.small.linear_add` | دالة |
| `كولاب_فولد_فوسيد_وبس_اتينتيون` | `colabfold_kernels.fused_ops.attention` | دالة |
| `كولاب_فولد_فوسيد_وبس_اتينتيون_انحياز_ستريد` | `colabfold_kernels.fused_ops.attention_bias_stride` | دالة |
| `كولاب_فولد_فوسيد_وبس_اوتبوت_بروجيكتيون` | `colabfold_kernels.fused_ops.output_projection` | دالة |
| `كولاب_فولد_فوسيد_وبس_اوتبوت_بروجيكتيون_لن` | `colabfold_kernels.fused_ops.output_projection_ln` | دالة |
| `كولاب_فولد_فوسيد_وبس_باكيد_اتينتيون` | `colabfold_kernels.fused_ops.packed_attention` | دالة |
| `كولاب_فولد_فوسيد_وبس_ترانسيتيون` | `colabfold_kernels.fused_ops.transition` | دالة |
| `كولاب_فولد_فوسيد_وبس_ترانسيتيون_لن` | `colabfold_kernels.fused_ops.transition_ln` | دالة |
| `كولاب_فولد_فوسيد_وبس_تريمول_يبيلوجوي` | `colabfold_kernels.fused_ops.trimul_epilogue` | دالة |
| `كولاب_فولد_فوسيد_وبس_تريمول_يبيلوجوي_لن` | `colabfold_kernels.fused_ops.trimul_epilogue_ln` | دالة |
| `كولاب_فولد_فوسيد_وبس_جاتيد_دوال_بروج` | `colabfold_kernels.fused_ops.gated_dual_proj` | دالة |
| `كولاب_فولد_فوسيد_وبس_جاتيد_قيم` | `colabfold_kernels.fused_ops.gated_values` | دالة |
| `كولاب_فولد_فوسيد_وبس_جلو_ترانسيتيون` | `colabfold_kernels.fused_ops.glu_transition` | دالة |
| `كولاب_فولد_فوسيد_وبس_ريجيستير_في_تارجيتس` | `colabfold_kernels.fused_ops.register_ffi_targets` | دالة |
| `كولاب_فولد_فوسيد_وبس_فب_8_اتينتيون` | `colabfold_kernels.fused_ops.fp8_attention` | دالة |
| `كولاب_فولد_فوسيد_وبس_فب_8_اتينتيون_سلوتس` | `colabfold_kernels.fused_ops.fp8_attention_slots` | دالة |
| `كولاب_فولد_فوسيد_وبس_فب_8_كونتراكتيون` | `colabfold_kernels.fused_ops.fp8_contraction` | دالة |
| `كولاب_فولد_فوسيد_وبس_قسّم_ترانسيتيون` | `colabfold_kernels.fused_ops.split_transition` | دالة |
| `كولاب_فولد_فوسيد_وبس_لن_بروجيكتيون` | `colabfold_kernels.fused_ops.ln_projection` | دالة |
| `كولاب_فولد_فوسيد_وبس_لن_جاتيد_دوال_بروج` | `colabfold_kernels.fused_ops.ln_gated_dual_proj` | دالة |
| `كولاب_فولد_فوسيد_وبس_لير_نورم` | `colabfold_kernels.fused_ops.layer_norm` | دالة |
| `كولاب_فولد_فوسيد_وبس_ليف_كونتراكتيون` | `colabfold_kernels.fused_ops.live_contraction` | دالة |
| `كولاب_فولد_فوسيد_وبس_هالف_اتينتيون` | `colabfold_kernels.fused_ops.half_attention` | دالة |
| `كولاب_فولد_فوسيد_وبس_وبم_اوتير` | `colabfold_kernels.fused_ops.opm_outer` | دالة |
| `كولاب_فولد_فوسيد_وبس_وبم_بروجيكتيون` | `colabfold_kernels.fused_ops.opm_projection` | دالة |
| `كولاب_فولد_فوسيد_وبس_وبم_حدّث` | `colabfold_kernels.fused_ops.opm_update` | دالة |
| `كولاب_فولد_فولتا_افيلابل` | `colabfold_kernels.volta.available` | دالة |
| `كولاب_فولد_فولتا_باكيد_افيلابل` | `colabfold_kernels.volta.packed_available` | دالة |
| `كولاب_فولد_فولتا_بروجيكتيون_سوبورتيد` | `colabfold_kernels.volta.projection_supported` | دالة |
| `كولاب_فولد_فولتا_بود_افيلابل` | `colabfold_kernels.volta.bwd_available` | دالة |
| `كولاب_فولد_فولتا_ترانسيتيون_سوبورتيد` | `colabfold_kernels.volta.transition_supported` | دالة |
| `كولاب_فولد_فولتا_سوبورتس` | `colabfold_kernels.volta.supports` | دالة |
| `كولاب_فولد_فولتا_فوسيد_افيلابل` | `colabfold_kernels.volta.fused_available` | دالة |
| `كولاب_فولد_فولتا_فولتا_اتينتيون` | `colabfold_kernels.volta.volta_attention` | دالة |
| `كولاب_فولد_فولتا_فولتا_اوتبوت_بروجيكتيون` | `colabfold_kernels.volta.volta_output_projection` | دالة |
| `كولاب_فولد_فولتا_فولتا_ترانسيتيون` | `colabfold_kernels.volta.volta_transition` | دالة |
| `كولاب_فولد_فولتا_فولتا_تريمول_يبيلوجوي_لن` | `colabfold_kernels.volta.volta_trimul_epilogue_ln` | دالة |
| `كولاب_فولد_فولتا_فولتا_جاتيد_دوال_بروج` | `colabfold_kernels.volta.volta_gated_dual_proj` | دالة |
| `كولاب_فولد_فولتا_فولتا_لن_بروجيكتيون` | `colabfold_kernels.volta.volta_ln_projection` | دالة |
| `كولاب_فولد_فولتا_فولتا_لن_جاتيد_دوال_بروج` | `colabfold_kernels.volta.volta_ln_gated_dual_proj` | دالة |
| `كولاب_فولد_فولتا_فولتا_لير_نورم` | `colabfold_kernels.volta.volta_layer_norm` | دالة |
| `كولاب_فولد_فولتا_فولتا_وبم_اوتير` | `colabfold_kernels.volta.volta_opm_outer` | دالة |
| `كولاب_فولد_فولتا_فولتا_وبم_حدّث` | `colabfold_kernels.volta.volta_opm_update` | دالة |
| `كولاب_فولد_فولتا_لن_جدب_سوبورتيد` | `colabfold_kernels.volta.ln_gdp_supported` | دالة |
| `كولاب_فولد_فولتا_وبس_افيلابل` | `colabfold_kernels.volta.ops_available` | دالة |
| `كولاب_فولد_فولتا_وبم_اوتير_سوبورتيد` | `colabfold_kernels.volta.opm_outer_supported` | دالة |
| `كولاب_فولد_كونتراكت_ريف_فب_8_كونتراكت` | `colabfold_kernels.contract.ref_fp8_contract` | دالة |
| `كولاب_فولد_كونتراكت_ريف_ليف_كونتراكت` | `colabfold_kernels.contract.ref_live_contract` | دالة |
| `كولاب_فولد_كونتراكت_سوبورتيد` | `colabfold_kernels.contract.supported` | دالة |
| `كولاب_فولد_كونتراكت_فب_8_كونتراكت` | `colabfold_kernels.contract.fp8_contract` | دالة |
| `كولاب_فولد_كونتراكت_ليف_كونتراكت` | `colabfold_kernels.contract.live_contract` | دالة |
| `كولاب_فولد_ليريد_اكتيف` | `colabfold_kernels.layered.active` | دالة |
| `كولاب_فولد_ليريد_اوتسيد` | `colabfold_kernels.layered.outside` | دالة |
| `كولاب_فولد_ليريد_بالاس_استدعاء` | `colabfold_kernels.layered.pallas_call` | دالة |
| `كولاب_فولد_ليريد_جيت` | `colabfold_kernels.layered.jit` | دالة |
| `كولاب_فولد_ليريد_ريبيند` | `colabfold_kernels.layered.rebind` | دالة |
| `كولاب_فولد_ليريد_ريجيستير` | `colabfold_kernels.layered.register` | دالة |
| `كولاب_فولد_ليريد_ستاك` | `colabfold_kernels.layered.stack` | دالة |
| `كولاب_فولد_ليريد_ستاكيد` | `colabfold_kernels.layered.stacked` | دالة |
| `كولاب_فولد_ليريد_سوسبينديد` | `colabfold_kernels.layered.suspended` | دالة |
| `كولاب_فولد_ليريد_طبّق` | `colabfold_kernels.layered.map` | دالة |
| `كولاب_فولد_ليريد_فهرس` | `colabfold_kernels.layered.index` | دالة |
| `كولاب_فولد_مجبو_اتن_سوبورتيد` | `colabfold_kernels.mgpu_attn.supported` | دالة |
| `كولاب_فولد_وبم_اوتير_سوبورتيد` | `colabfold_kernels.opm.outer_supported` | دالة |
| `كولاب_فولد_وبم_بروج_سوبورتيد` | `colabfold_kernels.opm.proj_supported` | دالة |
| `كولاب_فولد_وبم_ريف_وبم_اوتير` | `colabfold_kernels.opm.ref_opm_outer` | دالة |
| `كولاب_فولد_وبم_ريف_وبم_بروجيكتيون` | `colabfold_kernels.opm.ref_opm_projection` | دالة |
| `كولاب_فولد_وبم_ريف_وبم_حدّث` | `colabfold_kernels.opm.ref_opm_update` | دالة |
| `كولاب_فولد_وبم_سوبورتيد` | `colabfold_kernels.opm.supported` | دالة |
| `كولاب_فولد_وبم_وبم_اوتير` | `colabfold_kernels.opm.opm_outer` | دالة |
| `كولاب_فولد_وبم_وبم_بروجيكتيون` | `colabfold_kernels.opm.opm_projection` | دالة |
| `كولاب_فولد_وبم_وبم_حدّث` | `colabfold_kernels.opm.opm_update` | دالة |
| `كولاب_فولد_باكيد_اتن_GEMM_KEEP` | `colabfold_kernels.packed_attn.GEMM_KEEP` | ثابت |
| `كولاب_فولد_باكيد_اتن_LOG2E` | `colabfold_kernels.packed_attn.LOG2E` | ثابت |
| `كولاب_فولد_باكيد_اتن_NEG` | `colabfold_kernels.packed_attn.NEG` | ثابت |
| `كولاب_فولد_باكيد_اتن_SLOT_LOOP` | `colabfold_kernels.packed_attn.SLOT_LOOP` | ثابت |
| `كولاب_فولد_ترانسيتيون_SMALL_XLA` | `colabfold_kernels.transition.SMALL_XLA` | ثابت |
| `كولاب_فولد_ترانسيتيون_SPLIT_ROWS` | `colabfold_kernels.transition.SPLIT_ROWS` | ثابت |
| `كولاب_فولد_تري_فلاش_E4M3_MAX` | `colabfold_kernels.tri_flash.E4M3_MAX` | ثابت |
| `كولاب_فولد_تري_فلاش_LOG2E` | `colabfold_kernels.tri_flash.LOG2E` | ثابت |
| `كولاب_فولد_تري_فلاش_NEG` | `colabfold_kernels.tri_flash.NEG` | ثابت |
| `كولاب_فولد_تري_فلاش_NEG16` | `colabfold_kernels.tri_flash.NEG16` | ثابت |
| `كولاب_فولد_تري_فلاش_P_SHIFT` | `colabfold_kernels.tri_flash.P_SHIFT` | ثابت |
| `كولاب_فولد_تري_مول_SMALL_GDP` | `colabfold_kernels.tri_mul.SMALL_GDP` | ثابت |
| `كولاب_فولد_ديفوسيون_DEC` | `colabfold_kernels.diffusion.DEC` | ثابت |
| `كولاب_فولد_ديفوسيون_ENC` | `colabfold_kernels.diffusion.ENC` | ثابت |
| `كولاب_فولد_ديفوسيون_H` | `colabfold_kernels.diffusion.H` | ثابت |
| `كولاب_فولد_ديفوسيون_NUM_AF3_ريستيبيس` | `colabfold_kernels.diffusion.NUM_AF3_RESTYPES` | ثابت |
| `كولاب_فولد_ديفوسيون_TOK` | `colabfold_kernels.diffusion.TOK` | ثابت |
| `كولاب_فولد_ديفوسيون_TOK_شاريد` | `colabfold_kernels.diffusion.TOK_SHARED` | ثابت |
| `كولاب_فولد_ديفوسيون_كونتراكت` | `colabfold_kernels.diffusion.CONTRACT` | ثابت |
| `كولاب_فولد_سمال_MAX_ROWS` | `colabfold_kernels.small.MAX_ROWS` | ثابت |
| `كولاب_فولد_كونتراكت_LIVE_ROUND` | `colabfold_kernels.contract.LIVE_ROUND` | ثابت |
| `كولاب_فولد_كونتراكت_LIVE_تارجيت` | `colabfold_kernels.contract.LIVE_TARGET` | ثابت |
| `كولاب_فولد_كونتراكت_تارجيت` | `colabfold_kernels.contract.TARGET` | ثابت |
| `كولاب_فولد_مجبو_اتن_LOG2E` | `colabfold_kernels.mgpu_attn.LOG2E` | ثابت |
| `كولاب_فولد_مجبو_اتن_NEG` | `colabfold_kernels.mgpu_attn.NEG` | ثابت |
