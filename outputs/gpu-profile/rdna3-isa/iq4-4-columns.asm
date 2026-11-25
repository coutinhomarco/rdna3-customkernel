
mmvq.hsaco:	file format elf64-amdgpu
	.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"

Disassembly of section .text:

00000000001ac800 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii>:
	s_clause 0x2                                               // 0000001AC800: BF850002
	s_load_b128 s[4:7], s[0:1], 0x18                           // 0000001AC804: F4080100 F8000018
	s_load_b128 s[8:11], s[0:1], null                          // 0000001AC80C: F4080200 F8000000
	s_load_b64 s[2:3], s[0:1], 0x10                            // 0000001AC814: F4040080 F8000010
	v_lshrrev_b32_e32 v1, 5, v0                                // 0000001AC81C: 32020085
	v_and_b32_e32 v4, 31, v0                                   // 0000001AC820: 3608009F
	s_delay_alu instid0(VALU_DEP_2)                            // 0000001AC824: BF870002
	v_lshl_or_b32 v1, s15, 2, v1                               // 0000001AC828: D6560001 0405040F
	s_waitcnt lgkmcnt(0)                                       // 0000001AC830: BF89FC07
	s_cmp_lt_i32 s4, 1                                         // 0000001AC834: BF048104
	s_cbranch_scc1 331                                         // 0000001AC838: BFA2014B <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x568>
	v_dual_mov_b32 v6, 0 :: v_dual_and_b32 v3, 7, v0           // 0000001AC83C: CA240080 06020087
	v_lshlrev_b32_e32 v2, 2, v0                                // 0000001AC844: 30040082
	v_lshrrev_b32_e32 v5, 3, v4                                // 0000001AC848: 320A0883
	v_bfe_u32 v7, v0, 1, 2                                     // 0000001AC84C: D6100007 02090300
	s_delay_alu instid0(VALU_DEP_4)                            // 0000001AC854: BF870004
	v_lshlrev_b32_e32 v0, 2, v3                                // 0000001AC858: 30000682
	v_lshlrev_b32_e32 v11, 2, v4                               // 0000001AC85C: 30160882
	v_and_b32_e32 v8, 4, v2                                    // 0000001AC860: 36100484
	v_lshlrev_b32_e32 v9, 1, v3                                // 0000001AC864: 30120681
	v_mad_u64_u32 v[2:3], null, s5, v1, v[5:6]                 // 0000001AC868: D6FE7C02 04160205
	v_lshlrev_b32_e32 v10, 2, v0                               // 0000001AC870: 30140082
	v_lshlrev_b32_e32 v11, 2, v11                              // 0000001AC874: 30161682
	v_dual_mov_b32 v5, 0 :: v_dual_lshlrev_b32 v12, 2, v4      // 0000001AC878: CA220080 050C0882
	v_dual_mov_b32 v3, 0 :: v_dual_mov_b32 v0, 0               // 0000001AC880: CA100080 03000080
	s_mov_b32 s1, 0                                            // 0000001AC888: BE810080
	s_mul_i32 s7, s4, 0x240                                    // 0000001AC88C: 9607FF04 00000240
	s_mul_i32 s12, s4, 0x360                                   // 0000001AC894: 960CFF04 00000360
	s_mul_i32 s13, s4, 0x120                                   // 0000001AC89C: 960DFF04 00000120
	s_mov_b32 s5, 0xf6eaddcf                                   // 0000001AC8A4: BE8500FF F6EADDCF
	s_mov_b32 s14, 0x71594535                                  // 0000001AC8AC: BE8E00FF 71594535
	s_mov_b32 s15, 0x4040404                                   // 0000001AC8B4: BE8F00FF 04040404
	s_mov_b32 s0, s1                                           // 0000001AC8BC: BE800001
	v_mad_i64_i32 v[13:14], null, 0x88, v2, s[8:9]             // 0000001AC8C0: D6FF7C0D 002204FF 00000088
	s_lshl_b64 s[16:17], s[0:1], 2                             // 0000001AC8CC: 84908200
	s_mov_b32 s19, s1                                          // 0000001AC8D0: BE930001
	s_add_u32 s16, s10, s16                                    // 0000001AC8D4: 8010100A
	s_addc_u32 s17, s11, s17                                   // 0000001AC8D8: 8211110B
	s_add_i32 s18, s13, s0                                     // 0000001AC8DC: 8112000D
	s_mov_b32 s21, s1                                          // 0000001AC8E0: BE950001
	s_lshl_b64 s[18:19], s[18:19], 2                           // 0000001AC8E4: 84928212
	v_add_co_u32 v15, vcc_lo, v13, v7                          // 0000001AC8E8: D7006A0F 02020F0D
	global_load_b32 v49, v[13:14], off                         // 0000001AC8F0: DC520000 317C000D
	v_add_co_ci_u32_e64 v16, null, 0, v14, vcc_lo              // 0000001AC8F8: D5207C10 01AA1C80
	v_add_co_u32 v13, vcc_lo, v13, v10                         // 0000001AC900: D7006A0D 0202150D
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AC908: BF870001
	v_add_co_ci_u32_e64 v14, null, 0, v14, vcc_lo              // 0000001AC90C: D5207C0E 01AA1C80
	s_clause 0x1                                               // 0000001AC914: BF850001
	global_load_u8 v50, v[15:16], off offset:4                 // 0000001AC918: DC420004 327C000F
	global_load_b128 v[13:16], v[13:14], off offset:8          // 0000001AC920: DC5E0008 0D7C000D
	s_add_u32 s18, s10, s18                                    // 0000001AC928: 8012120A
	s_addc_u32 s19, s11, s19                                   // 0000001AC92C: 8213130B
	s_add_i32 s20, s7, s0                                      // 0000001AC930: 81140007
	s_clause 0x1                                               // 0000001AC934: BF850001
	global_load_b128 v[17:20], v11, s[16:17]                   // 0000001AC938: DC5E0000 1110000B
	global_load_b128 v[21:24], v11, s[18:19]                   // 0000001AC940: DC5E0000 1512000B
	s_lshl_b64 s[20:21], s[20:21], 2                           // 0000001AC948: 84948214
	s_mov_b32 s23, s1                                          // 0000001AC94C: BE970001
	s_add_u32 s20, s10, s20                                    // 0000001AC950: 8014140A
	s_addc_u32 s21, s11, s21                                   // 0000001AC954: 8215150B
	s_add_i32 s22, s12, s0                                     // 0000001AC958: 8116000C
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)// 0000001AC95C: BF870499
	s_lshl_b64 s[22:23], s[22:23], 2                           // 0000001AC960: 84968216
	s_add_u32 s22, s10, s22                                    // 0000001AC964: 8016160A
	s_addc_u32 s23, s11, s23                                   // 0000001AC968: 8217170B
	s_clause 0x9                                               // 0000001AC96C: BF850009
	global_load_b128 v[25:28], v11, s[20:21]                   // 0000001AC970: DC5E0000 1914000B
	global_load_b128 v[29:32], v11, s[22:23]                   // 0000001AC978: DC5E0000 1D16000B
	global_load_b128 v[33:36], v11, s[16:17] offset:512        // 0000001AC980: DC5E0200 2110000B
	global_load_b128 v[37:40], v11, s[18:19] offset:512        // 0000001AC988: DC5E0200 2512000B
	global_load_b128 v[41:44], v11, s[20:21] offset:512        // 0000001AC990: DC5E0200 2914000B
	global_load_b128 v[45:48], v11, s[22:23] offset:512        // 0000001AC998: DC5E0200 2D16000B
	global_load_b32 v51, v12, s[16:17] offset:1024             // 0000001AC9A0: DC520400 3310000C
	global_load_b32 v52, v12, s[18:19] offset:1024             // 0000001AC9A8: DC520400 3412000C
	global_load_b32 v53, v12, s[20:21] offset:1024             // 0000001AC9B0: DC520400 3514000C
	global_load_b32 v54, v12, s[22:23] offset:1024             // 0000001AC9B8: DC520400 3616000C
	s_add_i32 s4, s4, -1                                       // 0000001AC9C0: 8104C104
	s_addk_i32 s0, 0x120                                       // 0000001AC9C4: B7800120
	s_cmp_eq_u32 s4, 0                                         // 0000001AC9C8: BF068004
	s_waitcnt vmcnt(14)                                        // 0000001AC9CC: BF893BF7
	v_lshrrev_b32_e32 v55, 16, v49                             // 0000001AC9D0: 326E6290
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AC9D4: BF870001
	v_lshrrev_b32_e32 v55, v9, v55                             // 0000001AC9D8: 326E6F09
	s_waitcnt vmcnt(13)                                        // 0000001AC9DC: BF8937F7
	v_bfe_u32 v50, v50, v8, 4                                  // 0000001AC9E0: D6100032 02121132
	s_waitcnt vmcnt(12)                                        // 0000001AC9E8: BF8933F7
	v_ashrrev_i32_e32 v56, 4, v13                              // 0000001AC9EC: 34701A84
	v_and_b32_e32 v57, 0x7070707, v13                          // 0000001AC9F0: 36721AFF 07070707
	v_lshrrev_b32_e32 v13, 1, v13                              // 0000001AC9F8: 321A1A81
	v_ashrrev_i32_e32 v58, 4, v14                              // 0000001AC9FC: 34741C84
	v_and_b32_e32 v59, 0x7070707, v14                          // 0000001ACA00: 36761CFF 07070707
	v_and_b32_e32 v65, 0x7070707, v56                          // 0000001ACA08: 368270FF 07070707
	v_perm_b32 v64, s5, 0xbfad9881, v57                        // 0000001ACA10: D6440040 04E5FE05 BFAD9881
	v_perm_b32 v57, s14, 0x26190d01, v57                       // 0000001ACA1C: D6440039 04E5FE0E 26190D01
	v_and_or_b32 v13, v13, s15, 0x3020100                      // 0000001ACA28: D657000D 03FC1F0D 03020100
	v_lshrrev_b32_e32 v56, 1, v56                              // 0000001ACA34: 32707081
	v_lshrrev_b32_e32 v14, 1, v14                              // 0000001ACA38: 321C1C81
	v_perm_b32 v72, s5, 0xbfad9881, v65                        // 0000001ACA3C: D6440048 0505FE05 BFAD9881
	v_perm_b32 v65, s14, 0x26190d01, v65                       // 0000001ACA48: D6440041 0505FE0E 26190D01
	v_perm_b32 v13, v57, v64, v13                              // 0000001ACA54: D644000D 04368139
	v_and_or_b32 v56, v56, s15, 0x3020100                      // 0000001ACA5C: D6570038 03FC1F38 03020100
	v_perm_b32 v66, s5, 0xbfad9881, v59                        // 0000001ACA68: D6440042 04EDFE05 BFAD9881
	v_and_b32_e32 v67, 0x7070707, v58                          // 0000001ACA74: 368674FF 07070707
	v_perm_b32 v59, s14, 0x26190d01, v59                       // 0000001ACA7C: D644003B 04EDFE0E 26190D01
	v_and_or_b32 v14, v14, s15, 0x3020100                      // 0000001ACA88: D657000E 03FC1F0E 03020100
	v_lshrrev_b32_e32 v58, 1, v58                              // 0000001ACA94: 32747481
	v_perm_b32 v56, v65, v72, v56                              // 0000001ACA98: D6440038 04E29141
	s_waitcnt vmcnt(11)                                        // 0000001ACAA0: BF892FF7
	v_dot4_i32_i8 v17, v13, v17, 0                             // 0000001ACAA4: CC164011 7A02230D
	s_waitcnt vmcnt(10)                                        // 0000001ACAAC: BF892BF7
	v_dot4_i32_i8 v21, v13, v21, 0                             // 0000001ACAB0: CC164015 7A022B0D
	s_waitcnt vmcnt(9)                                         // 0000001ACAB8: BF8927F7
	v_dot4_i32_i8 v25, v13, v25, 0                             // 0000001ACABC: CC164019 7A02330D
	s_waitcnt vmcnt(8)                                         // 0000001ACAC4: BF8923F7
	v_dot4_i32_i8 v13, v13, v29, 0                             // 0000001ACAC8: CC16400D 7A023B0D
	v_ashrrev_i32_e32 v60, 4, v15                              // 0000001ACAD0: 34781E84
	v_and_b32_e32 v61, 0x7070707, v15                          // 0000001ACAD4: 367A1EFF 07070707
	v_lshrrev_b32_e32 v15, 1, v15                              // 0000001ACADC: 321E1E81
	v_perm_b32 v57, s5, 0xbfad9881, v67                        // 0000001ACAE0: D6440039 050DFE05 BFAD9881
	v_perm_b32 v64, s14, 0x26190d01, v67                       // 0000001ACAEC: D6440040 050DFE0E 26190D01
	v_perm_b32 v14, v59, v66, v14                              // 0000001ACAF8: D644000E 043A853B
	v_and_or_b32 v58, v58, s15, 0x3020100                      // 0000001ACB00: D657003A 03FC1F3A 03020100
	s_waitcnt vmcnt(7)                                         // 0000001ACB0C: BF891FF7
	v_dot4_i32_i8 v17, v56, v33, v17                           // 0000001ACB10: CC164011 7C464338
	s_waitcnt vmcnt(6)                                         // 0000001ACB18: BF891BF7
	v_dot4_i32_i8 v21, v56, v37, v21                           // 0000001ACB1C: CC164015 7C564B38
	s_waitcnt vmcnt(5)                                         // 0000001ACB24: BF8917F7
	v_dot4_i32_i8 v25, v56, v41, v25                           // 0000001ACB28: CC164019 7C665338
	s_waitcnt vmcnt(4)                                         // 0000001ACB30: BF8913F7
	v_dot4_i32_i8 v13, v56, v45, v13                           // 0000001ACB34: CC16400D 7C365B38
	v_perm_b32 v68, s5, 0xbfad9881, v61                        // 0000001ACB3C: D6440044 04F5FE05 BFAD9881
	v_and_b32_e32 v69, 0x7070707, v60                          // 0000001ACB48: 368A78FF 07070707
	v_perm_b32 v61, s14, 0x26190d01, v61                       // 0000001ACB50: D644003D 04F5FE0E 26190D01
	v_and_or_b32 v15, v15, s15, 0x3020100                      // 0000001ACB5C: D657000F 03FC1F0F 03020100
	v_lshrrev_b32_e32 v60, 1, v60                              // 0000001ACB68: 32787881
	v_perm_b32 v29, v64, v57, v58                              // 0000001ACB6C: D644001D 04EA7340
	v_dot4_i32_i8 v17, v14, v18, v17                           // 0000001ACB74: CC164011 7C46250E
	v_dot4_i32_i8 v18, v14, v22, v21                           // 0000001ACB7C: CC164012 7C562D0E
	v_dot4_i32_i8 v21, v14, v26, v25                           // 0000001ACB84: CC164015 7C66350E
	v_dot4_i32_i8 v13, v14, v30, v13                           // 0000001ACB8C: CC16400D 7C363D0E
	v_ashrrev_i32_e32 v62, 4, v16                              // 0000001ACB94: 347C2084
	v_and_b32_e32 v63, 0x7070707, v16                          // 0000001ACB98: 367E20FF 07070707
	v_lshrrev_b32_e32 v16, 1, v16                              // 0000001ACBA0: 32202081
	v_perm_b32 v59, s5, 0xbfad9881, v69                        // 0000001ACBA4: D644003B 0515FE05 BFAD9881
	v_perm_b32 v66, s14, 0x26190d01, v69                       // 0000001ACBB0: D6440042 0515FE0E 26190D01
	v_perm_b32 v15, v61, v68, v15                              // 0000001ACBBC: D644000F 043E893D
	v_and_or_b32 v60, v60, s15, 0x3020100                      // 0000001ACBC4: D657003C 03FC1F3C 03020100
	v_dot4_i32_i8 v17, v29, v34, v17                           // 0000001ACBD0: CC164011 7C46451D
	v_dot4_i32_i8 v18, v29, v38, v18                           // 0000001ACBD8: CC164012 7C4A4D1D
	v_dot4_i32_i8 v21, v29, v42, v21                           // 0000001ACBE0: CC164015 7C56551D
	v_dot4_i32_i8 v13, v29, v46, v13                           // 0000001ACBE8: CC16400D 7C365D1D
	v_perm_b32 v70, s5, 0xbfad9881, v63                        // 0000001ACBF0: D6440046 04FDFE05 BFAD9881
	v_and_b32_e32 v71, 0x7070707, v62                          // 0000001ACBFC: 368E7CFF 07070707
	v_perm_b32 v63, s14, 0x26190d01, v63                       // 0000001ACC04: D644003F 04FDFE0E 26190D01
	v_and_or_b32 v16, v16, s15, 0x3020100                      // 0000001ACC10: D6570010 03FC1F10 03020100
	v_lshrrev_b32_e32 v62, 1, v62                              // 0000001ACC1C: 327C7C81
	v_perm_b32 v22, v66, v59, v60                              // 0000001ACC20: D6440016 04F27742
	v_dot4_i32_i8 v17, v15, v19, v17                           // 0000001ACC28: CC164011 7C46270F
	v_dot4_i32_i8 v18, v15, v23, v18                           // 0000001ACC30: CC164012 7C4A2F0F
	v_dot4_i32_i8 v19, v15, v27, v21                           // 0000001ACC38: CC164013 7C56370F
	v_dot4_i32_i8 v13, v15, v31, v13                           // 0000001ACC40: CC16400D 7C363F0F
	v_lshlrev_b32_e32 v55, 4, v55                              // 0000001ACC48: 306E6E84
	v_perm_b32 v61, s5, 0xbfad9881, v71                        // 0000001ACC4C: D644003D 051DFE05 BFAD9881
	v_perm_b32 v67, s14, 0x26190d01, v71                       // 0000001ACC58: D6440043 051DFE0E 26190D01
	v_perm_b32 v16, v63, v70, v16                              // 0000001ACC64: D6440010 04428D3F
	v_and_or_b32 v14, v62, s15, 0x3020100                      // 0000001ACC6C: D657000E 03FC1F3E 03020100
	v_dot4_i32_i8 v17, v22, v35, v17                           // 0000001ACC78: CC164011 7C464716
	v_dot4_i32_i8 v18, v22, v39, v18                           // 0000001ACC80: CC164012 7C4A4F16
	v_dot4_i32_i8 v19, v22, v43, v19                           // 0000001ACC88: CC164013 7C4E5716
	v_dot4_i32_i8 v13, v22, v47, v13                           // 0000001ACC90: CC16400D 7C365F16
	v_and_or_b32 v15, v55, 48, v50                             // 0000001ACC98: D657000F 04C96137
	v_perm_b32 v14, v67, v61, v14                              // 0000001ACCA0: D644000E 043A7B43
	v_dot4_i32_i8 v17, v16, v20, v17                           // 0000001ACCA8: CC164011 7C462910
	v_dot4_i32_i8 v18, v16, v24, v18                           // 0000001ACCB0: CC164012 7C4A3110
	v_dot4_i32_i8 v19, v16, v28, v19                           // 0000001ACCB8: CC164013 7C4E3910
	v_dot4_i32_i8 v13, v16, v32, v13                           // 0000001ACCC0: CC16400D 7C364110
	v_subrev_nc_u32_e32 v15, 32, v15                           // 0000001ACCC8: 4E1E1EA0
	v_dot4_i32_i8 v16, v14, v36, v17                           // 0000001ACCCC: CC164010 7C46490E
	v_dot4_i32_i8 v17, v14, v40, v18                           // 0000001ACCD4: CC164011 7C4A510E
	v_dot4_i32_i8 v18, v14, v44, v19                           // 0000001ACCDC: CC164012 7C4E590E
	v_dot4_i32_i8 v13, v14, v48, v13                           // 0000001ACCE4: CC16400D 7C36610E
	s_waitcnt vmcnt(1)                                         // 0000001ACCEC: BF8907F7
	v_fma_mix_f32 v19, v49, v53, neg(0) op_sel_hi:[1,0,0]      // 0000001ACCF0: CC200013 8A026B31
	v_mul_lo_u32 v14, v16, v15                                 // 0000001ACCF8: D72C000E 02021F10
	v_mul_lo_u32 v16, v17, v15                                 // 0000001ACD00: D72C0010 02021F11
	v_mul_lo_u32 v17, v18, v15                                 // 0000001ACD08: D72C0011 02021F12
	v_mul_lo_u32 v13, v13, v15                                 // 0000001ACD10: D72C000D 02021F0D
	v_fma_mix_f32 v15, v49, v51, neg(0) op_sel_hi:[1,0,0]      // 0000001ACD18: CC20000F 8A026731
	v_fma_mix_f32 v18, v49, v52, neg(0) op_sel_hi:[1,0,0]      // 0000001ACD20: CC200012 8A026931
	s_waitcnt vmcnt(0)                                         // 0000001ACD28: BF8903F7
	v_fma_mix_f32 v20, v49, v54, neg(0) op_sel_hi:[1,0,0]      // 0000001ACD2C: CC200014 8A026D31
	v_cvt_f32_i32_e32 v14, v14                                 // 0000001ACD34: 7E1C0B0E
	v_cvt_f32_i32_e32 v16, v16                                 // 0000001ACD38: 7E200B10
	v_cvt_f32_i32_e32 v17, v17                                 // 0000001ACD3C: 7E220B11
	v_cvt_f32_i32_e32 v13, v13                                 // 0000001ACD40: 7E1A0B0D
	v_add_nc_u32_e32 v2, 4, v2                                 // 0000001ACD44: 4A040484
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACD48: BF870214
	v_dual_fmac_f32 v6, v15, v14 :: v_dual_fmac_f32 v5, v18, v16// 0000001ACD4C: C8001D0F 06042112
	v_fmac_f32_e32 v3, v19, v17                                // 0000001ACD54: 56062313
	s_delay_alu instid0(VALU_DEP_4)                            // 0000001ACD58: BF870004
	v_fmac_f32_e32 v0, v20, v13                                // 0000001ACD5C: 56001B14
	s_cbranch_scc0 65239                                       // 0000001ACD60: BFA1FED7 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0xc0>
	s_branch 4                                                 // 0000001ACD64: BFA00004 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x578>
	v_dual_mov_b32 v0, 0 :: v_dual_mov_b32 v3, 0               // 0000001ACD68: CA100080 00020080
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v6, 0               // 0000001ACD70: CA100080 05060080
	v_mbcnt_lo_u32_b32 v2, -1, 0                               // 0000001ACD78: D71F0002 020100C1
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_3)// 0000001ACD80: BF8701C1
	v_bfi_b32 v10, v2, 0, 32                                   // 0000001ACD84: D612000A 02810102
	v_xor_b32_e32 v7, 16, v2                                   // 0000001ACD8C: 3A0E0490
	v_xor_b32_e32 v8, 8, v2                                    // 0000001ACD90: 3A100488
	v_xor_b32_e32 v13, 1, v2                                   // 0000001ACD94: 3A1A0481
	v_cmp_lt_u32_e32 vcc_lo, v7, v10                           // 0000001ACD98: 7C921507
	v_cndmask_b32_e32 v7, v2, v7, vcc_lo                       // 0000001ACD9C: 020E0F02
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000001ACDA0: BF8700A4
	v_cmp_lt_u32_e32 vcc_lo, v8, v10                           // 0000001ACDA4: 7C921508
	v_cndmask_b32_e32 v8, v2, v8, vcc_lo                       // 0000001ACDA8: 02101102
	v_lshlrev_b32_e32 v8, 2, v8                                // 0000001ACDAC: 30101082
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_4) | instid1(VALU_DEP_1)// 0000001ACDB0: BF8700D4
	v_lshlrev_b32_e32 v7, 2, v7                                // 0000001ACDB4: 300E0E82
	ds_bpermute_b32 v9, v7, v6                                 // 0000001ACDB8: DACC0000 09000607
	s_waitcnt lgkmcnt(0)                                       // 0000001ACDC0: BF89FC07
	v_add_f32_e32 v9, v6, v9                                   // 0000001ACDC4: 06121306
	v_xor_b32_e32 v6, 4, v2                                    // 0000001ACDC8: 3A0C0484
	v_cmp_lt_u32_e32 vcc_lo, v6, v10                           // 0000001ACDCC: 7C921506
	v_cndmask_b32_e32 v6, v2, v6, vcc_lo                       // 0000001ACDD0: 020C0D02
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001ACDD4: BF870001
	v_lshlrev_b32_e32 v6, 2, v6                                // 0000001ACDD8: 300C0C82
	ds_bpermute_b32 v11, v8, v9                                // 0000001ACDDC: DACC0000 0B000908
	s_waitcnt lgkmcnt(0)                                       // 0000001ACDE4: BF89FC07
	v_add_f32_e32 v11, v9, v11                                 // 0000001ACDE8: 06161709
	v_xor_b32_e32 v9, 2, v2                                    // 0000001ACDEC: 3A120482
	ds_bpermute_b32 v12, v6, v11                               // 0000001ACDF0: DACC0000 0C000B06
	v_cmp_lt_u32_e32 vcc_lo, v9, v10                           // 0000001ACDF8: 7C921509
	v_cndmask_b32_e32 v9, v2, v9, vcc_lo                       // 0000001ACDFC: 02121302
	v_cmp_lt_u32_e32 vcc_lo, v13, v10                          // 0000001ACE00: 7C92150D
	v_cndmask_b32_e32 v2, v2, v13, vcc_lo                      // 0000001ACE04: 02041B02
	v_cmp_eq_u32_e32 vcc_lo, 0, v4                             // 0000001ACE08: 7C940880
	s_delay_alu instid0(VALU_DEP_2)                            // 0000001ACE0C: BF870002
	v_lshlrev_b32_e32 v10, 2, v2                               // 0000001ACE10: 30140482
	v_lshlrev_b32_e32 v9, 2, v9                                // 0000001ACE14: 30121282
	s_waitcnt lgkmcnt(0)                                       // 0000001ACE18: BF89FC07
	v_add_f32_e32 v11, v11, v12                                // 0000001ACE1C: 0616190B
	ds_bpermute_b32 v12, v9, v11                               // 0000001ACE20: DACC0000 0C000B09
	s_waitcnt lgkmcnt(0)                                       // 0000001ACE28: BF89FC07
	v_add_f32_e32 v11, v11, v12                                // 0000001ACE2C: 0616190B
	ds_bpermute_b32 v12, v10, v11                              // 0000001ACE30: DACC0000 0C000B0A
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001ACE38: BE81206A
	s_cbranch_execz 13                                         // 0000001ACE3C: BFA5000D <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x674>
	v_ashrrev_i32_e32 v2, 31, v1                               // 0000001ACE40: 3404029F
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_2)// 0000001ACE44: BF870131
	v_lshlrev_b64 v[13:14], 2, v[1:2]                          // 0000001ACE48: D73C000D 02020282
	s_waitcnt lgkmcnt(0)                                       // 0000001ACE50: BF89FC07
	v_add_f32_e32 v2, v11, v12                                 // 0000001ACE54: 0604190B
	v_add_co_u32 v13, s0, s2, v13                              // 0000001ACE58: D700000D 02021A02
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001ACE60: BF870001
	v_add_co_ci_u32_e64 v14, null, s3, v14, s0                 // 0000001ACE64: D5207C0E 00021C03
	global_store_b32 v[13:14], v2, off                         // 0000001ACE6C: DC6A0000 007C020D
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001ACE74: 8C7E017E
	ds_bpermute_b32 v2, v7, v5                                 // 0000001ACE78: DACC0000 02000507
	s_waitcnt lgkmcnt(0)                                       // 0000001ACE80: BF89FC07
	v_add_f32_e32 v2, v5, v2                                   // 0000001ACE84: 06040505
	ds_bpermute_b32 v4, v8, v2                                 // 0000001ACE88: DACC0000 04000208
	s_waitcnt lgkmcnt(0)                                       // 0000001ACE90: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001ACE94: 06040902
	ds_bpermute_b32 v4, v6, v2                                 // 0000001ACE98: DACC0000 04000206
	s_waitcnt lgkmcnt(0)                                       // 0000001ACEA0: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001ACEA4: 06040902
	ds_bpermute_b32 v4, v9, v2                                 // 0000001ACEA8: DACC0000 04000209
	s_waitcnt lgkmcnt(0)                                       // 0000001ACEB0: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001ACEB4: 06040902
	ds_bpermute_b32 v4, v10, v2                                // 0000001ACEB8: DACC0000 0400020A
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001ACEC0: BE81206A
	s_cbranch_execz 14                                         // 0000001ACEC4: BFA5000E <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x700>
	s_waitcnt lgkmcnt(0)                                       // 0000001ACEC8: BF89FC07
	v_dual_add_f32 v2, v2, v4 :: v_dual_add_nc_u32 v11, s6, v1 // 0000001ACECC: C9200902 020A0206
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ACED4: BF870091
	v_ashrrev_i32_e32 v12, 31, v11                             // 0000001ACED8: 3418169F
	v_lshlrev_b64 v[11:12], 2, v[11:12]                        // 0000001ACEDC: D73C000B 02021682
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ACEE4: BF870091
	v_add_co_u32 v11, s0, s2, v11                              // 0000001ACEE8: D700000B 02021602
	v_add_co_ci_u32_e64 v12, null, s3, v12, s0                 // 0000001ACEF0: D5207C0C 00021803
	global_store_b32 v[11:12], v2, off                         // 0000001ACEF8: DC6A0000 007C020B
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001ACF00: 8C7E017E
	ds_bpermute_b32 v2, v7, v3                                 // 0000001ACF04: DACC0000 02000307
	s_waitcnt lgkmcnt(0)                                       // 0000001ACF0C: BF89FC07
	v_add_f32_e32 v2, v3, v2                                   // 0000001ACF10: 06040503
	ds_bpermute_b32 v3, v8, v2                                 // 0000001ACF14: DACC0000 03000208
	s_waitcnt lgkmcnt(0)                                       // 0000001ACF1C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001ACF20: 06040702
	ds_bpermute_b32 v3, v6, v2                                 // 0000001ACF24: DACC0000 03000206
	s_waitcnt lgkmcnt(0)                                       // 0000001ACF2C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001ACF30: 06040702
	ds_bpermute_b32 v3, v9, v2                                 // 0000001ACF34: DACC0000 03000209
	s_waitcnt lgkmcnt(0)                                       // 0000001ACF3C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001ACF40: 06040702
	ds_bpermute_b32 v3, v10, v2                                // 0000001ACF44: DACC0000 0300020A
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001ACF4C: BE81206A
	s_cbranch_execz 15                                         // 0000001ACF50: BFA5000F <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x790>
	v_lshl_add_u32 v4, s6, 1, v1                               // 0000001ACF54: D6460004 04050206
	s_waitcnt lgkmcnt(0)                                       // 0000001ACF5C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001ACF60: 06040702
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ACF64: BF870092
	v_ashrrev_i32_e32 v5, 31, v4                               // 0000001ACF68: 340A089F
	v_lshlrev_b64 v[4:5], 2, v[4:5]                            // 0000001ACF6C: D73C0004 02020882
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ACF74: BF870091
	v_add_co_u32 v4, s0, s2, v4                                // 0000001ACF78: D7000004 02020802
	v_add_co_ci_u32_e64 v5, null, s3, v5, s0                   // 0000001ACF80: D5207C05 00020A03
	global_store_b32 v[4:5], v2, off                           // 0000001ACF88: DC6A0000 007C0204
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001ACF90: 8C7E017E
	ds_bpermute_b32 v2, v7, v0                                 // 0000001ACF94: DACC0000 02000007
	s_waitcnt lgkmcnt(0)                                       // 0000001ACF9C: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001ACFA0: 06000500
	ds_bpermute_b32 v2, v8, v0                                 // 0000001ACFA4: DACC0000 02000008
	s_waitcnt lgkmcnt(0)                                       // 0000001ACFAC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001ACFB0: 06000500
	ds_bpermute_b32 v2, v6, v0                                 // 0000001ACFB4: DACC0000 02000006
	s_waitcnt lgkmcnt(0)                                       // 0000001ACFBC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001ACFC0: 06000500
	ds_bpermute_b32 v2, v9, v0                                 // 0000001ACFC4: DACC0000 02000009
	s_waitcnt lgkmcnt(0)                                       // 0000001ACFCC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001ACFD0: 06000500
	ds_bpermute_b32 v2, v10, v0                                // 0000001ACFD4: DACC0000 0200000A
	s_and_saveexec_b32 s0, vcc_lo                              // 0000001ACFDC: BE80206A
	s_cbranch_execz 15                                         // 0000001ACFE0: BFA5000F <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x820>
	s_waitcnt lgkmcnt(0)                                       // 0000001ACFE4: BF89FC07
	v_mad_u64_u32 v[3:4], null, s6, 3, v[1:2]                  // 0000001ACFE8: D6FE7C03 04050606
	v_add_f32_e32 v0, v0, v2                                   // 0000001ACFF0: 06000500
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ACFF4: BF870092
	v_ashrrev_i32_e32 v4, 31, v3                               // 0000001ACFF8: 3408069F
	v_lshlrev_b64 v[3:4], 2, v[3:4]                            // 0000001ACFFC: D73C0003 02020682
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD004: BF870091
	v_add_co_u32 v3, vcc_lo, s2, v3                            // 0000001AD008: D7006A03 02020602
	v_add_co_ci_u32_e64 v4, null, s3, v4, vcc_lo               // 0000001AD010: D5207C04 01AA0803
	global_store_b32 v[3:4], v0, off                           // 0000001AD018: DC6A0000 007C0003
	s_endpgm                                                   // 0000001AD020: BFB00000
		...
