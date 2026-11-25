
work/ssm-gate/gate.hsaco:	file format elf64-amdgpu
	.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"

Disassembly of section .text:

00000000000a6f00 <_ZN9rdna_gateL13softplus_gateILb1EEEvPKfS2_S2_Pfii>:
	s_load_b64 s[8:9], s[0:1], 0x20                            // 0000000A6F00: F4040200 F8000020
	v_cmp_gt_u32_e32 vcc_lo, 48, v0                            // 0000000A6F08: 7C9800B0
	s_waitcnt lgkmcnt(0)                                       // 0000000A6F0C: BF89FC07
	s_cmp_lt_i32 s15, s9                                       // 0000000A6F10: BF04090F
	s_cselect_b32 s2, -1, 0                                    // 0000000A6F14: 980280C1
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)// 0000000A6F18: BF870499
	s_and_b32 s2, vcc_lo, s2                                   // 0000000A6F1C: 8B02026A
	s_and_saveexec_b32 s3, s2                                  // 0000000A6F20: BE832002
	s_cbranch_execz 236                                        // 0000000A6F24: BFA500EC <_ZN9rdna_gateL13softplus_gateILb1EEEvPKfS2_S2_Pfii+0x3d8>
	s_load_b256 s[0:7], s[0:1], null                           // 0000000A6F28: F40C0000 F8000000
	v_mad_u64_u32 v[1:2], null, s8, s15, v[0:1]                // 0000000A6F30: D6FE7C01 04001E08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A6F38: BF870091
	v_ashrrev_i32_e32 v2, 31, v1                               // 0000000A6F3C: 3404029F
	v_lshlrev_b64 v[1:2], 2, v[1:2]                            // 0000000A6F40: D73C0001 02020282
	s_waitcnt lgkmcnt(0)                                       // 0000000A6F48: BF89FC07
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A6F4C: BF870091
	v_add_co_u32 v3, vcc_lo, s0, v1                            // 0000000A6F50: D7006A03 02020200
	v_add_co_ci_u32_e64 v4, null, s1, v2, vcc_lo               // 0000000A6F58: D5207C04 01AA0401
	v_lshlrev_b32_e32 v1, 2, v0                                // 0000000A6F60: 30020082
	s_mov_b32 s0, exec_lo                                      // 0000000A6F64: BE80007E
	global_load_b32 v2, v[3:4], off                            // 0000000A6F68: DC520000 027C0003
	global_load_b32 v3, v1, s[2:3]                             // 0000000A6F70: DC520000 03020001
	s_waitcnt vmcnt(0)                                         // 0000000A6F78: BF8903F7
	v_add_f32_e32 v2, v2, v3                                   // 0000000A6F7C: 06040702
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000A6F80: BF870001
	v_cmpx_nlt_f32_e32 0x41a00000, v2                          // 0000000A6F84: 7D3C04FF 41A00000
	s_cbranch_execz 192                                        // 0000000A6F8C: BFA500C0 <_ZN9rdna_gateL13softplus_gateILb1EEEvPKfS2_S2_Pfii+0x390>
	v_mul_f32_e32 v3, 0x3fb8aa3b, v2                           // 0000000A6F90: 100604FF 3FB8AA3B
	v_cmp_ngt_f32_e32 vcc_lo, 0xc2ce8ed0, v2                   // 0000000A6F98: 7C3604FF C2CE8ED0
	s_mov_b32 s1, 0x3e9b6dac                                   // 0000000A6FA0: BE8100FF 3E9B6DAC
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A6FA8: BF870122
	v_rndne_f32_e32 v4, v3                                     // 0000000A6FAC: 7E084703
	v_fma_f32 v5, 0x3fb8aa3b, v2, -v3                          // 0000000A6FB0: D6130005 840E04FF 3FB8AA3B
	v_sub_f32_e32 v3, v3, v4                                   // 0000000A6FBC: 08060903
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A6FC0: BF870122
	v_fmamk_f32 v5, v2, 0x32a5705f, v5                         // 0000000A6FC4: 580A0B02 32A5705F
	v_cvt_i32_f32_e32 v4, v4                                   // 0000000A6FCC: 7E081104
	v_add_f32_e32 v3, v3, v5                                   // 0000000A6FD0: 06060B03
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_1)// 0000000A6FD4: BF8700B1
	v_exp_f32_e32 v3, v3                                       // 0000000A6FD8: 7E064B03
	s_waitcnt_depctr depctr_va_vdst(0)                         // 0000000A6FDC: BF880F9F
	v_ldexp_f32 v3, v3, v4                                     // 0000000A6FE0: D71C0003 02020903
	v_cndmask_b32_e32 v3, 0, v3, vcc_lo                        // 0000000A6FE8: 02060680
	v_cmp_nlt_f32_e32 vcc_lo, 0x42b17218, v2                   // 0000000A6FEC: 7C3C04FF 42B17218
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A6FF4: BF870092
	v_cndmask_b32_e32 v2, 0x7f800000, v3, vcc_lo               // 0000000A6FF8: 020406FF 7F800000
	v_add_f32_e32 v3, 1.0, v2                                  // 0000000A7000: 060604F2
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A7004: BF870121
	v_frexp_mant_f32_e32 v4, v3                                // 0000000A7008: 7E088103
	v_frexp_exp_i32_f32_e32 v5, v3                             // 0000000A700C: 7E0A7F03
	v_cmp_gt_f32_e32 vcc_lo, 0x3f2aaaab, v4                    // 0000000A7010: 7C2808FF 3F2AAAAB
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A7018: BF870122
	v_subrev_co_ci_u32_e64 v4, null, 0, v5, vcc_lo             // 0000000A701C: D5227C04 01AA0A80
	v_add_f32_e32 v5, -1.0, v3                                 // 0000000A7024: 060A06F3
	v_sub_nc_u32_e32 v6, 0, v4                                 // 0000000A7028: 4C0C0880
	v_cvt_f32_i32_e32 v4, v4                                   // 0000000A702C: 7E080B04
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000A7030: BF870193
	v_sub_f32_e32 v7, v5, v3                                   // 0000000A7034: 080E0705
	v_ldexp_f32 v3, v3, v6                                     // 0000000A7038: D71C0003 02020D03
	v_sub_f32_e32 v5, v2, v5                                   // 0000000A7040: 080A0B02
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000A7044: BF870193
	v_add_f32_e32 v7, 1.0, v7                                  // 0000000A7048: 060E0EF2
	v_add_f32_e32 v8, 1.0, v3                                  // 0000000A704C: 061006F2
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7050: BF870112
	v_add_f32_e32 v5, v5, v7                                   // 0000000A7054: 060A0F05
	v_add_f32_e32 v7, -1.0, v8                                 // 0000000A7058: 060E10F3
	v_cmp_neq_f32_e32 vcc_lo, 0x7f800000, v2                   // 0000000A705C: 7C3A04FF 7F800000
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 0000000A7064: BF870223
	v_ldexp_f32 v5, v5, v6                                     // 0000000A7068: D71C0005 02020D05
	v_add_f32_e32 v6, -1.0, v3                                 // 0000000A7070: 060C06F3
	v_sub_f32_e32 v7, v3, v7                                   // 0000000A7074: 080E0F03
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7078: BF870112
	v_add_f32_e32 v9, 1.0, v6                                  // 0000000A707C: 06120CF2
	v_add_f32_e32 v7, v5, v7                                   // 0000000A7080: 060E0F05
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7084: BF870112
	v_sub_f32_e32 v3, v3, v9                                   // 0000000A7088: 08061303
	v_add_f32_e32 v9, v8, v7                                   // 0000000A708C: 06120F08
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7090: BF870112
	v_add_f32_e32 v3, v5, v3                                   // 0000000A7094: 06060705
	v_rcp_f32_e32 v5, v9                                       // 0000000A7098: 7E0A5509
	v_sub_f32_e32 v8, v8, v9                                   // 0000000A709C: 08101308
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A70A0: BF870091
	v_dual_add_f32 v10, v6, v3 :: v_dual_add_f32 v7, v7, v8    // 0000000A70A4: C9080706 0A061107
	v_sub_f32_e32 v6, v6, v10                                  // 0000000A70AC: 080C1506
	s_waitcnt_depctr depctr_va_vdst(0)                         // 0000000A70B0: BF880F9F
	v_mul_f32_e32 v11, v10, v5                                 // 0000000A70B4: 10160B0A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A70B8: BF870091
	v_dual_add_f32 v3, v3, v6 :: v_dual_mul_f32 v12, v9, v11   // 0000000A70BC: C9060D03 030C1709
	v_fma_f32 v8, v11, v9, -v12                                // 0000000A70C4: D6130008 8432130B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A70CC: BF870091
	v_fmac_f32_e32 v8, v11, v7                                 // 0000000A70D0: 56100F0B
	v_add_f32_e32 v13, v12, v8                                 // 0000000A70D4: 061A110C
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A70D8: BF870121
	v_sub_f32_e32 v14, v10, v13                                // 0000000A70DC: 081C1B0A
	v_sub_f32_e32 v6, v13, v12                                 // 0000000A70E0: 080C190D
	v_sub_f32_e32 v10, v10, v14                                // 0000000A70E4: 08141D0A
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A70E8: BF870112
	v_sub_f32_e32 v6, v6, v8                                   // 0000000A70EC: 080C1106
	v_sub_f32_e32 v10, v10, v13                                // 0000000A70F0: 08141B0A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A70F4: BF870091
	v_add_f32_e32 v3, v3, v10                                  // 0000000A70F8: 06061503
	v_add_f32_e32 v3, v6, v3                                   // 0000000A70FC: 06060706
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A7100: BF870091
	v_add_f32_e32 v6, v14, v3                                  // 0000000A7104: 060C070E
	v_mul_f32_e32 v8, v5, v6                                   // 0000000A7108: 10100D05
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A710C: BF870091
	v_dual_sub_f32 v13, v14, v6 :: v_dual_mul_f32 v10, v9, v8  // 0000000A7110: C9460D0E 0D0A1109
	v_add_f32_e32 v3, v3, v13                                  // 0000000A7118: 06061B03
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A711C: BF870092
	v_fma_f32 v9, v8, v9, -v10                                 // 0000000A7120: D6130009 842A1308
	v_fmac_f32_e32 v9, v8, v7                                  // 0000000A7128: 56120F08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A712C: BF870091
	v_add_f32_e32 v7, v10, v9                                  // 0000000A7130: 060E130A
	v_sub_f32_e32 v12, v6, v7                                  // 0000000A7134: 08180F06
	v_sub_f32_e32 v10, v7, v10                                 // 0000000A7138: 08141507
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A713C: BF870092
	v_sub_f32_e32 v6, v6, v12                                  // 0000000A7140: 080C1906
	v_sub_f32_e32 v6, v6, v7                                   // 0000000A7144: 080C0F06
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7148: BF870113
	v_sub_f32_e32 v7, v10, v9                                  // 0000000A714C: 080E130A
	v_add_f32_e32 v3, v3, v6                                   // 0000000A7150: 06060D03
	v_add_f32_e32 v6, v11, v8                                  // 0000000A7154: 060C110B
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7158: BF870112
	v_add_f32_e32 v3, v7, v3                                   // 0000000A715C: 06060707
	v_sub_f32_e32 v7, v6, v11                                  // 0000000A7160: 080E1706
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7164: BF870112
	v_add_f32_e32 v3, v12, v3                                  // 0000000A7168: 0606070C
	v_sub_f32_e32 v7, v8, v7                                   // 0000000A716C: 080E0F08
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A7170: BF870092
	v_mul_f32_e32 v3, v5, v3                                   // 0000000A7174: 10060705
	v_add_f32_e32 v3, v7, v3                                   // 0000000A7178: 06060707
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A717C: BF870091
	v_add_f32_e32 v5, v6, v3                                   // 0000000A7180: 060A0706
	v_mul_f32_e32 v7, v5, v5                                   // 0000000A7184: 100E0B05
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A7188: BF870121
	v_fmaak_f32 v8, s1, v7, 0x3ecc95a3                         // 0000000A718C: 5A100E01 3ECC95A3
	v_mul_f32_e32 v9, v5, v7                                   // 0000000A7194: 10120F05
	v_dual_fmaak_f32 v7, v7, v8, 0x3f2aaada :: v_dual_add_f32 v8, v5, v5// 0000000A7198: C8481107 07080B05 3F2AAADA
	v_sub_f32_e32 v5, v5, v6                                   // 0000000A71A4: 080A0D05
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000A71A8: BF870122
	v_mul_f32_e32 v7, v9, v7                                   // 0000000A71AC: 100E0F09
	v_mul_f32_e32 v9, 0x3f317218, v4                           // 0000000A71B0: 101208FF 3F317218
	v_dual_sub_f32 v3, v3, v5 :: v_dual_add_f32 v6, v8, v7     // 0000000A71B8: C9480B03 03060F08
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A71C0: BF870111
	v_add_f32_e32 v3, v3, v3                                   // 0000000A71C4: 06060703
	v_sub_f32_e32 v5, v6, v8                                   // 0000000A71C8: 080A1106
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A71CC: BF870094
	v_fma_f32 v8, 0x3f317218, v4, -v9                          // 0000000A71D0: D6130008 842608FF 3F317218
	v_dual_sub_f32 v5, v7, v5 :: v_dual_fmamk_f32 v4, v4, 0xb102e308, v8// 0000000A71DC: C9440B07 05041104 B102E308
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A71E8: BF870111
	v_add_f32_e32 v3, v3, v5                                   // 0000000A71EC: 06060B03
	v_add_f32_e32 v5, v9, v4                                   // 0000000A71F0: 060A0909
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A71F4: BF870112
	v_add_f32_e32 v7, v6, v3                                   // 0000000A71F8: 060E0706
	v_sub_f32_e32 v9, v5, v9                                   // 0000000A71FC: 08121305
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 0000000A7200: BF8701A2
	v_add_f32_e32 v8, v5, v7                                   // 0000000A7204: 06100F05
	v_sub_f32_e32 v6, v7, v6                                   // 0000000A7208: 080C0D07
	v_sub_f32_e32 v4, v4, v9                                   // 0000000A720C: 08081304
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A7210: BF870092
	v_dual_sub_f32 v10, v8, v5 :: v_dual_sub_f32 v3, v3, v6    // 0000000A7214: C94A0B08 0A020D03
	v_sub_f32_e32 v11, v8, v10                                 // 0000000A721C: 08161508
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7220: BF870112
	v_dual_sub_f32 v6, v7, v10 :: v_dual_add_f32 v7, v4, v3    // 0000000A7224: C9481507 06060704
	v_sub_f32_e32 v5, v5, v11                                  // 0000000A722C: 080A1705
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A7230: BF870091
	v_dual_add_f32 v5, v6, v5 :: v_dual_sub_f32 v6, v7, v4     // 0000000A7234: C90A0B06 05060907
	v_add_f32_e32 v5, v7, v5                                   // 0000000A723C: 060A0B07
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 0000000A7240: BF8701A2
	v_sub_f32_e32 v7, v7, v6                                   // 0000000A7244: 080E0D07
	v_sub_f32_e32 v3, v3, v6                                   // 0000000A7248: 08060D03
	v_add_f32_e32 v9, v8, v5                                   // 0000000A724C: 06120B08
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000A7250: BF870113
	v_sub_f32_e32 v4, v4, v7                                   // 0000000A7254: 08080F04
	v_sub_f32_e32 v6, v9, v8                                   // 0000000A7258: 080C1109
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A725C: BF870091
	v_dual_add_f32 v3, v3, v4 :: v_dual_sub_f32 v4, v5, v6     // 0000000A7260: C90A0903 03040D05
	v_add_f32_e32 v3, v3, v4                                   // 0000000A7268: 06060903
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A726C: BF870091
	v_add_f32_e32 v3, v9, v3                                   // 0000000A7270: 06060709
	v_cndmask_b32_e32 v3, 0x7f800000, v3, vcc_lo               // 0000000A7274: 020606FF 7F800000
	v_cmp_gt_f32_e64 vcc_lo, 0x33800000, |v2|                  // 0000000A727C: D414026A 020204FF 33800000
	s_delay_alu instid0(VALU_DEP_2)                            // 0000000A7288: BF870002
	v_cndmask_b32_e32 v2, v3, v2, vcc_lo                       // 0000000A728C: 02040503
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000A7290: 8C7E007E
	global_load_b32 v5, v1, s[4:5]                             // 0000000A7294: DC520000 05040001
	v_mad_u64_u32 v[3:4], null, s15, 48, v[0:1]                // 0000000A729C: D6FE7C03 0401600F
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A72A4: BF870091
	v_ashrrev_i32_e32 v4, 31, v3                               // 0000000A72A8: 3408069F
	v_lshlrev_b64 v[0:1], 2, v[3:4]                            // 0000000A72AC: D73C0000 02020682
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000A72B4: BF870091
	v_add_co_u32 v0, vcc_lo, s6, v0                            // 0000000A72B8: D7006A00 02020006
	v_add_co_ci_u32_e64 v1, null, s7, v1, vcc_lo               // 0000000A72C0: D5207C01 01AA0207
	s_waitcnt vmcnt(0)                                         // 0000000A72C8: BF8903F7
	v_mul_f32_e32 v2, v2, v5                                   // 0000000A72CC: 10040B02
	global_store_b32 v[0:1], v2, off                           // 0000000A72D0: DC6A0000 007C0200
	s_endpgm                                                   // 0000000A72D8: BFB00000
