"""مولّد تلقائياً — مكتبة colabfold_kernels لـ APL.

مكتبة colabfold_kernels للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية colabfold_kernels، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

COLABFOLD_KERNELS_FUNCS = {
    "كولاب_فولد_باكيد_اتن_اتينتيون_فيا": "colabfold_kernels.packed_attn.attention_via",
    "كولاب_فولد_باكيد_اتن_انحياز_ستريد": "colabfold_kernels.packed_attn.bias_stride",
    "كولاب_فولد_باكيد_اتن_اوتبوت_بروجيكتيون": "colabfold_kernels.packed_attn.output_projection",
    "كولاب_فولد_باكيد_اتن_اوتبوت_بروجيكتيون_سوبورتيد": "colabfold_kernels.packed_attn.output_projection_supported",
    "كولاب_فولد_باكيد_اتن_اوتبوت_بروجيكتيون_لن": "colabfold_kernels.packed_attn.output_projection_ln",
    "كولاب_فولد_باكيد_اتن_باكيد_اتينتيون": "colabfold_kernels.packed_attn.packed_attention",
    "كولاب_فولد_باكيد_اتن_بروجيكتيون_سوبورتيد": "colabfold_kernels.packed_attn.projection_supported",
    "كولاب_فولد_باكيد_اتن_تريم_ليميتس": "colabfold_kernels.packed_attn.trim_limits",
    "كولاب_فولد_باكيد_اتن_ريف_اوتبوت_بروجيكتيون": "colabfold_kernels.packed_attn.ref_output_projection",
    "كولاب_فولد_باكيد_اتن_ريف_اوتبوت_بروجيكتيون_لن": "colabfold_kernels.packed_attn.ref_output_projection_ln",
    "كولاب_فولد_باكيد_اتن_ريف_باكيد_اتينتيون": "colabfold_kernels.packed_attn.ref_packed_attention",
    "كولاب_فولد_باكيد_اتن_ريف_تريميد": "colabfold_kernels.packed_attn.ref_trimmed",
    "كولاب_فولد_باكيد_اتن_ريف_لن_بروجيكتيون": "colabfold_kernels.packed_attn.ref_ln_projection",
    "كولاب_فولد_باكيد_اتن_سلاب_روس": "colabfold_kernels.packed_attn.slab_rows",
    "كولاب_فولد_باكيد_اتن_سلاب_فهرس": "colabfold_kernels.packed_attn.slab_index",
    "كولاب_فولد_باكيد_اتن_قسّم_كماسك": "colabfold_kernels.packed_attn.split_kmask",
    "كولاب_فولد_باكيد_اتن_لن_بروجيكتيون": "colabfold_kernels.packed_attn.ln_projection",
    "كولاب_فولد_باكيد_اتن_لن_بروجيكتيون_سوبورتيد": "colabfold_kernels.packed_attn.ln_projection_supported",
    "كولاب_فولد_باكيد_اتن_مفتاح_ليد": "colabfold_kernels.packed_attn.key_lead",
    "كولاب_فولد_باكيد_اتن_مفتاح_ليميتس": "colabfold_kernels.packed_attn.key_limits",
    "كولاب_فولد_باكيد_اتن_ونسبليت_كف": "colabfold_kernels.packed_attn.unsplit_kv",
    "كولاب_فولد_ترانسيتيون_تانه_سيجمويد": "colabfold_kernels.transition.tanh_sigmoid",
    "كولاب_فولد_ترانسيتيون_جلو_سوبورتيد": "colabfold_kernels.transition.glu_supported",
    "كولاب_فولد_ترانسيتيون_ريف_ترانسيتيون": "colabfold_kernels.transition.ref_transition",
    "كولاب_فولد_ترانسيتيون_ريف_ترانسيتيون_لن": "colabfold_kernels.transition.ref_transition_ln",
    "كولاب_فولد_ترانسيتيون_ريف_جلو_ترانسيتيون": "colabfold_kernels.transition.ref_glu_transition",
    "كولاب_فولد_ترانسيتيون_ريف_قسّم_ترانسيتيون": "colabfold_kernels.transition.ref_split_transition",
    "كولاب_فولد_ترانسيتيون_ريف_قسّم_ترانسيتيون_لن": "colabfold_kernels.transition.ref_split_transition_ln",
    "كولاب_فولد_ترانسيتيون_ريف_لن": "colabfold_kernels.transition.ref_ln",
    "كولاب_فولد_ترانسيتيون_سوبورتيد": "colabfold_kernels.transition.supported",
    "كولاب_فولد_ترانسيتيون_سويش": "colabfold_kernels.transition.swish",
    "كولاب_فولد_ترانسيتيون_سيجمويد": "colabfold_kernels.transition.sigmoid",
    "كولاب_فولد_ترانسيتيون_فاست": "colabfold_kernels.transition.fast",
    "كولاب_فولد_ترانسيتيون_فوسيد_ترانسيتيون": "colabfold_kernels.transition.fused_transition",
    "كولاب_فولد_ترانسيتيون_قسّم_ترانسيتيون": "colabfold_kernels.transition.split_transition",
    "كولاب_فولد_ترانسيتيون_قسّم_ترانسيتيون_لن": "colabfold_kernels.transition.split_transition_ln",
    "كولاب_فولد_ترانسيتيون_قسّم_سوبورتيد": "colabfold_kernels.transition.split_supported",
    "كولاب_فولد_ترانسيتيون_لن_روس": "colabfold_kernels.transition.ln_rows",
    "كولاب_فولد_ترانسيتيون_ونليس_بادينج": "colabfold_kernels.transition.unless_padding",
    "كولاب_فولد_ترانسيتيون_يميتس_لن": "colabfold_kernels.transition.emits_ln",
    "كولاب_فولد_تري_فلاش_بالاس_اتينتيون": "colabfold_kernels.tri_flash.pallas_attention",
    "كولاب_فولد_تري_فلاش_ريف_اتن": "colabfold_kernels.tri_flash.ref_attn",
    "كولاب_فولد_تري_فلاش_سوب_يكسب_2_ه": "colabfold_kernels.tri_flash.sub_exp2_h",
    "كولاب_فولد_تري_فلاش_فب_8_سوبورتيد": "colabfold_kernels.tri_flash.fp8_supported",
    "كولاب_فولد_تري_فلاش_ي_4_م_3": "colabfold_kernels.tri_flash.e4m3",
    "كولاب_فولد_تري_فلاش_يكسب_2": "colabfold_kernels.tri_flash.exp2",
    "كولاب_فولد_تري_مول_بالاس_لير_نورم": "colabfold_kernels.tri_mul.pallas_layer_norm",
    "كولاب_فولد_تري_مول_تدفق_سوبورتيد": "colabfold_kernels.tri_mul.stream_supported",
    "كولاب_فولد_تري_مول_تريمول_يبيلوجوي": "colabfold_kernels.tri_mul.trimul_epilogue",
    "كولاب_فولد_تري_مول_تريمول_يبيلوجوي_لن": "colabfold_kernels.tri_mul.trimul_epilogue_ln",
    "كولاب_فولد_تري_مول_تيليد_سوبورتيد": "colabfold_kernels.tri_mul.tiled_supported",
    "كولاب_فولد_تري_مول_جاتيد_دوال_بروج": "colabfold_kernels.tri_mul.gated_dual_proj",
    "كولاب_فولد_تري_مول_ريف_تريمول_يبيلوجوي": "colabfold_kernels.tri_mul.ref_trimul_epilogue",
    "كولاب_فولد_تري_مول_ريف_تريمول_يبيلوجوي_لن": "colabfold_kernels.tri_mul.ref_trimul_epilogue_ln",
    "كولاب_فولد_تري_مول_ريف_جدب": "colabfold_kernels.tri_mul.ref_gdp",
    "كولاب_فولد_تري_مول_ريف_لن_جدب": "colabfold_kernels.tri_mul.ref_ln_gdp",
    "كولاب_فولد_تري_مول_ريف_لير_نورم": "colabfold_kernels.tri_mul.ref_layer_norm",
    "كولاب_فولد_تري_مول_لن_جاتيد_دوال_بروج": "colabfold_kernels.tri_mul.ln_gated_dual_proj",
    "كولاب_فولد_تري_مول_يبيلوجوي_سوبورتيد": "colabfold_kernels.tri_mul.epilogue_supported",
    "كولاب_فولد_جرادس_ديفيرينتيابل_جاتيد_دوال_بروج": "colabfold_kernels.grads.differentiable_gated_dual_proj",
    "كولاب_فولد_جرادس_ديفيرينتيابل_فيا": "colabfold_kernels.grads.differentiable_via",
    "كولاب_فولد_جرادس_ديفيرينتيابل_لير_نورم": "colabfold_kernels.grads.differentiable_layer_norm",
    "كولاب_فولد_ديفوسيون_ارتش": "colabfold_kernels.diffusion.arch",
    "كولاب_فولد_ديفوسيون_افيلابل": "colabfold_kernels.diffusion.available",
    "كولاب_فولد_ديفوسيون_ستشيدول": "colabfold_kernels.diffusion.schedule",
    "كولاب_فولد_ديفوسيون_سوبورتس": "colabfold_kernels.diffusion.supports",
    "كولاب_فولد_ديفوسيون_عينة": "colabfold_kernels.diffusion.sample",
    "كولاب_فولد_ديفوسيون_وفيريد": "colabfold_kernels.diffusion.override",
    "كولاب_فولد_ديفوسيون_ينستال": "colabfold_kernels.diffusion.install",
    "كولاب_فولد_ديفيك_امبير_ور_نيوير": "colabfold_kernels.device.ampere_or_newer",
    "كولاب_فولد_ديفيك_ديسباتش": "colabfold_kernels.device.dispatch",
    "كولاب_فولد_ديفيك_شاريد_ميموري_حد": "colabfold_kernels.device.shared_memory_limit",
    "كولاب_فولد_ديفيك_كومبوت_كابابيليتي": "colabfold_kernels.device.compute_capability",
    "كولاب_فولد_ديفيك_مسا_لن_سلسلة": "colabfold_kernels.device.msa_ln_chain",
    "كولاب_فولد_ريجكاب_ميتاداتا": "colabfold_kernels.regcap.metadata",
    "كولاب_فولد_ريجكاب_ينستال": "colabfold_kernels.regcap.install",
    "كولاب_فولد_سمال_ترانسيتيون": "colabfold_kernels.small.transition",
    "كولاب_فولد_سمال_ريف_لن_لينير": "colabfold_kernels.small.ref_ln_linear",
    "كولاب_فولد_سمال_ريف_لينير_أضف": "colabfold_kernels.small.ref_linear_add",
    "كولاب_فولد_سمال_سوبورتيد": "colabfold_kernels.small.supported",
    "كولاب_فولد_سمال_لن_لينير": "colabfold_kernels.small.ln_linear",
    "كولاب_فولد_سمال_لينير_أضف": "colabfold_kernels.small.linear_add",
    "كولاب_فولد_فوسيد_وبس_اتينتيون": "colabfold_kernels.fused_ops.attention",
    "كولاب_فولد_فوسيد_وبس_اتينتيون_انحياز_ستريد": "colabfold_kernels.fused_ops.attention_bias_stride",
    "كولاب_فولد_فوسيد_وبس_اوتبوت_بروجيكتيون": "colabfold_kernels.fused_ops.output_projection",
    "كولاب_فولد_فوسيد_وبس_اوتبوت_بروجيكتيون_لن": "colabfold_kernels.fused_ops.output_projection_ln",
    "كولاب_فولد_فوسيد_وبس_باكيد_اتينتيون": "colabfold_kernels.fused_ops.packed_attention",
    "كولاب_فولد_فوسيد_وبس_ترانسيتيون": "colabfold_kernels.fused_ops.transition",
    "كولاب_فولد_فوسيد_وبس_ترانسيتيون_لن": "colabfold_kernels.fused_ops.transition_ln",
    "كولاب_فولد_فوسيد_وبس_تريمول_يبيلوجوي": "colabfold_kernels.fused_ops.trimul_epilogue",
    "كولاب_فولد_فوسيد_وبس_تريمول_يبيلوجوي_لن": "colabfold_kernels.fused_ops.trimul_epilogue_ln",
    "كولاب_فولد_فوسيد_وبس_جاتيد_دوال_بروج": "colabfold_kernels.fused_ops.gated_dual_proj",
    "كولاب_فولد_فوسيد_وبس_جاتيد_قيم": "colabfold_kernels.fused_ops.gated_values",
    "كولاب_فولد_فوسيد_وبس_جلو_ترانسيتيون": "colabfold_kernels.fused_ops.glu_transition",
    "كولاب_فولد_فوسيد_وبس_ريجيستير_في_تارجيتس": "colabfold_kernels.fused_ops.register_ffi_targets",
    "كولاب_فولد_فوسيد_وبس_فب_8_اتينتيون": "colabfold_kernels.fused_ops.fp8_attention",
    "كولاب_فولد_فوسيد_وبس_فب_8_اتينتيون_سلوتس": "colabfold_kernels.fused_ops.fp8_attention_slots",
    "كولاب_فولد_فوسيد_وبس_فب_8_كونتراكتيون": "colabfold_kernels.fused_ops.fp8_contraction",
    "كولاب_فولد_فوسيد_وبس_قسّم_ترانسيتيون": "colabfold_kernels.fused_ops.split_transition",
    "كولاب_فولد_فوسيد_وبس_لن_بروجيكتيون": "colabfold_kernels.fused_ops.ln_projection",
    "كولاب_فولد_فوسيد_وبس_لن_جاتيد_دوال_بروج": "colabfold_kernels.fused_ops.ln_gated_dual_proj",
    "كولاب_فولد_فوسيد_وبس_لير_نورم": "colabfold_kernels.fused_ops.layer_norm",
    "كولاب_فولد_فوسيد_وبس_ليف_كونتراكتيون": "colabfold_kernels.fused_ops.live_contraction",
    "كولاب_فولد_فوسيد_وبس_هالف_اتينتيون": "colabfold_kernels.fused_ops.half_attention",
    "كولاب_فولد_فوسيد_وبس_وبم_اوتير": "colabfold_kernels.fused_ops.opm_outer",
    "كولاب_فولد_فوسيد_وبس_وبم_بروجيكتيون": "colabfold_kernels.fused_ops.opm_projection",
    "كولاب_فولد_فوسيد_وبس_وبم_حدّث": "colabfold_kernels.fused_ops.opm_update",
    "كولاب_فولد_فولتا_افيلابل": "colabfold_kernels.volta.available",
    "كولاب_فولد_فولتا_باكيد_افيلابل": "colabfold_kernels.volta.packed_available",
    "كولاب_فولد_فولتا_بروجيكتيون_سوبورتيد": "colabfold_kernels.volta.projection_supported",
    "كولاب_فولد_فولتا_بود_افيلابل": "colabfold_kernels.volta.bwd_available",
    "كولاب_فولد_فولتا_ترانسيتيون_سوبورتيد": "colabfold_kernels.volta.transition_supported",
    "كولاب_فولد_فولتا_سوبورتس": "colabfold_kernels.volta.supports",
    "كولاب_فولد_فولتا_فوسيد_افيلابل": "colabfold_kernels.volta.fused_available",
    "كولاب_فولد_فولتا_فولتا_اتينتيون": "colabfold_kernels.volta.volta_attention",
    "كولاب_فولد_فولتا_فولتا_اوتبوت_بروجيكتيون": "colabfold_kernels.volta.volta_output_projection",
    "كولاب_فولد_فولتا_فولتا_ترانسيتيون": "colabfold_kernels.volta.volta_transition",
    "كولاب_فولد_فولتا_فولتا_تريمول_يبيلوجوي_لن": "colabfold_kernels.volta.volta_trimul_epilogue_ln",
    "كولاب_فولد_فولتا_فولتا_جاتيد_دوال_بروج": "colabfold_kernels.volta.volta_gated_dual_proj",
    "كولاب_فولد_فولتا_فولتا_لن_بروجيكتيون": "colabfold_kernels.volta.volta_ln_projection",
    "كولاب_فولد_فولتا_فولتا_لن_جاتيد_دوال_بروج": "colabfold_kernels.volta.volta_ln_gated_dual_proj",
    "كولاب_فولد_فولتا_فولتا_لير_نورم": "colabfold_kernels.volta.volta_layer_norm",
    "كولاب_فولد_فولتا_فولتا_وبم_اوتير": "colabfold_kernels.volta.volta_opm_outer",
    "كولاب_فولد_فولتا_فولتا_وبم_حدّث": "colabfold_kernels.volta.volta_opm_update",
    "كولاب_فولد_فولتا_لن_جدب_سوبورتيد": "colabfold_kernels.volta.ln_gdp_supported",
    "كولاب_فولد_فولتا_وبس_افيلابل": "colabfold_kernels.volta.ops_available",
    "كولاب_فولد_فولتا_وبم_اوتير_سوبورتيد": "colabfold_kernels.volta.opm_outer_supported",
    "كولاب_فولد_كونتراكت_ريف_فب_8_كونتراكت": "colabfold_kernels.contract.ref_fp8_contract",
    "كولاب_فولد_كونتراكت_ريف_ليف_كونتراكت": "colabfold_kernels.contract.ref_live_contract",
    "كولاب_فولد_كونتراكت_سوبورتيد": "colabfold_kernels.contract.supported",
    "كولاب_فولد_كونتراكت_فب_8_كونتراكت": "colabfold_kernels.contract.fp8_contract",
    "كولاب_فولد_كونتراكت_ليف_كونتراكت": "colabfold_kernels.contract.live_contract",
    "كولاب_فولد_ليريد_اكتيف": "colabfold_kernels.layered.active",
    "كولاب_فولد_ليريد_اوتسيد": "colabfold_kernels.layered.outside",
    "كولاب_فولد_ليريد_بالاس_استدعاء": "colabfold_kernels.layered.pallas_call",
    "كولاب_فولد_ليريد_جيت": "colabfold_kernels.layered.jit",
    "كولاب_فولد_ليريد_ريبيند": "colabfold_kernels.layered.rebind",
    "كولاب_فولد_ليريد_ريجيستير": "colabfold_kernels.layered.register",
    "كولاب_فولد_ليريد_ستاك": "colabfold_kernels.layered.stack",
    "كولاب_فولد_ليريد_ستاكيد": "colabfold_kernels.layered.stacked",
    "كولاب_فولد_ليريد_سوسبينديد": "colabfold_kernels.layered.suspended",
    "كولاب_فولد_ليريد_طبّق": "colabfold_kernels.layered.map",
    "كولاب_فولد_ليريد_فهرس": "colabfold_kernels.layered.index",
    "كولاب_فولد_مجبو_اتن_سوبورتيد": "colabfold_kernels.mgpu_attn.supported",
    "كولاب_فولد_وبم_اوتير_سوبورتيد": "colabfold_kernels.opm.outer_supported",
    "كولاب_فولد_وبم_بروج_سوبورتيد": "colabfold_kernels.opm.proj_supported",
    "كولاب_فولد_وبم_ريف_وبم_اوتير": "colabfold_kernels.opm.ref_opm_outer",
    "كولاب_فولد_وبم_ريف_وبم_بروجيكتيون": "colabfold_kernels.opm.ref_opm_projection",
    "كولاب_فولد_وبم_ريف_وبم_حدّث": "colabfold_kernels.opm.ref_opm_update",
    "كولاب_فولد_وبم_سوبورتيد": "colabfold_kernels.opm.supported",
    "كولاب_فولد_وبم_وبم_اوتير": "colabfold_kernels.opm.opm_outer",
    "كولاب_فولد_وبم_وبم_بروجيكتيون": "colabfold_kernels.opm.opm_projection",
    "كولاب_فولد_وبم_وبم_حدّث": "colabfold_kernels.opm.opm_update",
}

COLABFOLD_KERNELS_CONSTS = {
    "كولاب_فولد_باكيد_اتن_GEMM_KEEP": "colabfold_kernels.packed_attn.GEMM_KEEP",
    "كولاب_فولد_باكيد_اتن_LOG2E": "colabfold_kernels.packed_attn.LOG2E",
    "كولاب_فولد_باكيد_اتن_NEG": "colabfold_kernels.packed_attn.NEG",
    "كولاب_فولد_باكيد_اتن_SLOT_LOOP": "colabfold_kernels.packed_attn.SLOT_LOOP",
    "كولاب_فولد_ترانسيتيون_SMALL_XLA": "colabfold_kernels.transition.SMALL_XLA",
    "كولاب_فولد_ترانسيتيون_SPLIT_ROWS": "colabfold_kernels.transition.SPLIT_ROWS",
    "كولاب_فولد_تري_فلاش_E4M3_MAX": "colabfold_kernels.tri_flash.E4M3_MAX",
    "كولاب_فولد_تري_فلاش_LOG2E": "colabfold_kernels.tri_flash.LOG2E",
    "كولاب_فولد_تري_فلاش_NEG": "colabfold_kernels.tri_flash.NEG",
    "كولاب_فولد_تري_فلاش_NEG16": "colabfold_kernels.tri_flash.NEG16",
    "كولاب_فولد_تري_فلاش_P_SHIFT": "colabfold_kernels.tri_flash.P_SHIFT",
    "كولاب_فولد_تري_مول_SMALL_GDP": "colabfold_kernels.tri_mul.SMALL_GDP",
    "كولاب_فولد_ديفوسيون_DEC": "colabfold_kernels.diffusion.DEC",
    "كولاب_فولد_ديفوسيون_ENC": "colabfold_kernels.diffusion.ENC",
    "كولاب_فولد_ديفوسيون_H": "colabfold_kernels.diffusion.H",
    "كولاب_فولد_ديفوسيون_NUM_AF3_ريستيبيس": "colabfold_kernels.diffusion.NUM_AF3_RESTYPES",
    "كولاب_فولد_ديفوسيون_TOK": "colabfold_kernels.diffusion.TOK",
    "كولاب_فولد_ديفوسيون_TOK_شاريد": "colabfold_kernels.diffusion.TOK_SHARED",
    "كولاب_فولد_ديفوسيون_كونتراكت": "colabfold_kernels.diffusion.CONTRACT",
    "كولاب_فولد_سمال_MAX_ROWS": "colabfold_kernels.small.MAX_ROWS",
    "كولاب_فولد_كونتراكت_LIVE_ROUND": "colabfold_kernels.contract.LIVE_ROUND",
    "كولاب_فولد_كونتراكت_LIVE_تارجيت": "colabfold_kernels.contract.LIVE_TARGET",
    "كولاب_فولد_كونتراكت_تارجيت": "colabfold_kernels.contract.TARGET",
    "كولاب_فولد_مجبو_اتن_LOG2E": "colabfold_kernels.mgpu_attn.LOG2E",
    "كولاب_فولد_مجبو_اتن_NEG": "colabfold_kernels.mgpu_attn.NEG",
}

IMPORT_MODULES = ['colabfold_kernels', 'colabfold_kernels.contract', 'colabfold_kernels.device', 'colabfold_kernels.diffusion', 'colabfold_kernels.fused_ops', 'colabfold_kernels.grads', 'colabfold_kernels.layered', 'colabfold_kernels.mgpu_attn', 'colabfold_kernels.opm', 'colabfold_kernels.packed_attn', 'colabfold_kernels.regcap', 'colabfold_kernels.small', 'colabfold_kernels.transition', 'colabfold_kernels.tri_flash', 'colabfold_kernels.tri_mul', 'colabfold_kernels.volta']
IMPORT_CHECK = r"(?<![\w.])(?:colabfold_kernels)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

COLABFOLD_KERNELS_HELP = [
    "# colabfold_kernels - مكتبة colabfold_kernels للغة APL",
]

_COLABFOLD_KERNELS_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _colabfold_kernels_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in COLABFOLD_KERNELS_CONSTS:
        return COLABFOLD_KERNELS_CONSTS[word]
    if word in COLABFOLD_KERNELS_FUNCS:
        return COLABFOLD_KERNELS_FUNCS[word] + (open_paren or "")
    return match.group(0)


def COLABFOLD_KERNELS_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _COLABFOLD_KERNELS_TOKEN.sub(_colabfold_kernels_replace, text)
