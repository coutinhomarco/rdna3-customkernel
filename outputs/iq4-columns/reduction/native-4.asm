
mmvq.hsaco:	file format elf64-amdgpu
	.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"

Disassembly of section .text:

00000000001ac800 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii>:
	s_clause 0x2                                               // 0000001AC800: BF850002
	s_load_b128 s[4:7], s[0:1], 0x18                           // 0000001AC804: F4080100 F8000018
	s_load_b128 s[8:11], s[0:1], null                          // 0000001AC80C: F4080200 F8000000
	s_load_b64 s[0:1], s[0:1], 0x10                            // 0000001AC814: F4040000 F8000010
	v_lshrrev_b32_e32 v1, 5, v0                                // 0000001AC81C: 32020085
	v_and_b32_e32 v4, 31, v0                                   // 0000001AC820: 3608009F
	s_delay_alu instid0(VALU_DEP_2)                            // 0000001AC824: BF870002
	v_lshl_or_b32 v1, s15, 2, v1                               // 0000001AC828: D6560001 0405040F
	s_waitcnt lgkmcnt(0)                                       // 0000001AC830: BF89FC07
	s_cmp_lt_i32 s4, 1                                         // 0000001AC834: BF048104
	s_cbranch_scc1 329                                         // 0000001AC838: BFA20149 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x560>
	v_and_b32_e32 v3, 7, v0                                    // 0000001AC83C: 36060087
	v_lshlrev_b32_e32 v2, 2, v0                                // 0000001AC840: 30040082
	v_lshrrev_b32_e32 v5, 3, v4                                // 0000001AC844: 320A0883
	v_bfe_u32 v7, v0, 1, 2                                     // 0000001AC848: D6100007 02090300
	v_mov_b32_e32 v0, 0                                        // 0000001AC850: 7E000280
	v_lshlrev_b32_e32 v6, 2, v3                                // 0000001AC854: 300C0682
	v_lshlrev_b32_e32 v11, 2, v4                               // 0000001AC858: 30160882
	v_and_b32_e32 v8, 4, v2                                    // 0000001AC85C: 36100484
	v_lshlrev_b32_e32 v9, 1, v3                                // 0000001AC860: 30120681
	v_lshlrev_b32_e32 v12, 2, v4                               // 0000001AC864: 30180882
	v_mad_u64_u32 v[2:3], null, s5, v1, v[5:6]                 // 0000001AC868: D6FE7C02 04160205
	v_lshlrev_b32_e32 v10, 2, v6                               // 0000001AC870: 30140C82
	v_dual_mov_b32 v6, 0 :: v_dual_lshlrev_b32 v11, 2, v11     // 0000001AC874: CA220080 060A1682
	v_mov_b32_e32 v5, 0                                        // 0000001AC87C: 7E0A0280
	v_mov_b32_e32 v3, 0                                        // 0000001AC880: 7E060280
	s_mov_b32 s3, 0                                            // 0000001AC884: BE830080
	s_mul_i32 s7, s4, 0x240                                    // 0000001AC888: 9607FF04 00000240
	s_mul_i32 s12, s4, 0x360                                   // 0000001AC890: 960CFF04 00000360
	s_mul_i32 s13, s4, 0x120                                   // 0000001AC898: 960DFF04 00000120
	s_mov_b32 s5, 0xf6eaddcf                                   // 0000001AC8A0: BE8500FF F6EADDCF
	s_mov_b32 s14, 0x71594535                                  // 0000001AC8A8: BE8E00FF 71594535
	s_mov_b32 s15, 0x4040404                                   // 0000001AC8B0: BE8F00FF 04040404
	s_mov_b32 s2, s3                                           // 0000001AC8B8: BE820003
	v_mad_i64_i32 v[13:14], null, 0x88, v2, s[8:9]             // 0000001AC8BC: D6FF7C0D 002204FF 00000088
	s_lshl_b64 s[16:17], s[2:3], 2                             // 0000001AC8C8: 84908202
	s_mov_b32 s19, s3                                          // 0000001AC8CC: BE930003
	s_add_u32 s16, s10, s16                                    // 0000001AC8D0: 8010100A
	s_addc_u32 s17, s11, s17                                   // 0000001AC8D4: 8211110B
	s_add_i32 s18, s13, s2                                     // 0000001AC8D8: 8112020D
	s_mov_b32 s21, s3                                          // 0000001AC8DC: BE950003
	s_lshl_b64 s[18:19], s[18:19], 2                           // 0000001AC8E0: 84928212
	v_add_co_u32 v15, vcc_lo, v13, v7                          // 0000001AC8E4: D7006A0F 02020F0D
	global_load_b32 v49, v[13:14], off                         // 0000001AC8EC: DC520000 317C000D
	v_add_co_ci_u32_e64 v16, null, 0, v14, vcc_lo              // 0000001AC8F4: D5207C10 01AA1C80
	v_add_co_u32 v13, vcc_lo, v13, v10                         // 0000001AC8FC: D7006A0D 0202150D
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AC904: BF870001
	v_add_co_ci_u32_e64 v14, null, 0, v14, vcc_lo              // 0000001AC908: D5207C0E 01AA1C80
	s_clause 0x1                                               // 0000001AC910: BF850001
	global_load_u8 v50, v[15:16], off offset:4                 // 0000001AC914: DC420004 327C000F
	global_load_b128 v[13:16], v[13:14], off offset:8          // 0000001AC91C: DC5E0008 0D7C000D
	s_add_u32 s18, s10, s18                                    // 0000001AC924: 8012120A
	s_addc_u32 s19, s11, s19                                   // 0000001AC928: 8213130B
	s_add_i32 s20, s7, s2                                      // 0000001AC92C: 81140207
	s_clause 0x1                                               // 0000001AC930: BF850001
	global_load_b128 v[17:20], v11, s[16:17]                   // 0000001AC934: DC5E0000 1110000B
	global_load_b128 v[21:24], v11, s[18:19]                   // 0000001AC93C: DC5E0000 1512000B
	s_lshl_b64 s[20:21], s[20:21], 2                           // 0000001AC944: 84948214
	s_mov_b32 s23, s3                                          // 0000001AC948: BE970003
	s_add_u32 s20, s10, s20                                    // 0000001AC94C: 8014140A
	s_addc_u32 s21, s11, s21                                   // 0000001AC950: 8215150B
	s_add_i32 s22, s12, s2                                     // 0000001AC954: 8116020C
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)// 0000001AC958: BF870499
	s_lshl_b64 s[22:23], s[22:23], 2                           // 0000001AC95C: 84968216
	s_add_u32 s22, s10, s22                                    // 0000001AC960: 8016160A
	s_addc_u32 s23, s11, s23                                   // 0000001AC964: 8217170B
	s_clause 0x9                                               // 0000001AC968: BF850009
	global_load_b128 v[25:28], v11, s[20:21]                   // 0000001AC96C: DC5E0000 1914000B
	global_load_b128 v[29:32], v11, s[22:23]                   // 0000001AC974: DC5E0000 1D16000B
	global_load_b128 v[33:36], v11, s[16:17] offset:512        // 0000001AC97C: DC5E0200 2110000B
	global_load_b128 v[37:40], v11, s[18:19] offset:512        // 0000001AC984: DC5E0200 2512000B
	global_load_b128 v[41:44], v11, s[20:21] offset:512        // 0000001AC98C: DC5E0200 2914000B
	global_load_b128 v[45:48], v11, s[22:23] offset:512        // 0000001AC994: DC5E0200 2D16000B
	global_load_b32 v51, v12, s[16:17] offset:1024             // 0000001AC99C: DC520400 3310000C
	global_load_b32 v52, v12, s[18:19] offset:1024             // 0000001AC9A4: DC520400 3412000C
	global_load_b32 v53, v12, s[20:21] offset:1024             // 0000001AC9AC: DC520400 3514000C
	global_load_b32 v54, v12, s[22:23] offset:1024             // 0000001AC9B4: DC520400 3616000C
	s_add_i32 s4, s4, -1                                       // 0000001AC9BC: 8104C104
	s_addk_i32 s2, 0x120                                       // 0000001AC9C0: B7820120
	s_cmp_eq_u32 s4, 0                                         // 0000001AC9C4: BF068004
	s_waitcnt vmcnt(14)                                        // 0000001AC9C8: BF893BF7
	v_lshrrev_b32_e32 v55, 16, v49                             // 0000001AC9CC: 326E6290
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AC9D0: BF870001
	v_lshrrev_b32_e32 v55, v9, v55                             // 0000001AC9D4: 326E6F09
	s_waitcnt vmcnt(13)                                        // 0000001AC9D8: BF8937F7
	v_bfe_u32 v50, v50, v8, 4                                  // 0000001AC9DC: D6100032 02121132
	s_waitcnt vmcnt(12)                                        // 0000001AC9E4: BF8933F7
	v_ashrrev_i32_e32 v56, 4, v13                              // 0000001AC9E8: 34701A84
	v_and_b32_e32 v57, 0x7070707, v13                          // 0000001AC9EC: 36721AFF 07070707
	v_lshrrev_b32_e32 v13, 1, v13                              // 0000001AC9F4: 321A1A81
	v_ashrrev_i32_e32 v58, 4, v14                              // 0000001AC9F8: 34741C84
	v_and_b32_e32 v59, 0x7070707, v14                          // 0000001AC9FC: 36761CFF 07070707
	v_and_b32_e32 v65, 0x7070707, v56                          // 0000001ACA04: 368270FF 07070707
	v_perm_b32 v64, s5, 0xbfad9881, v57                        // 0000001ACA0C: D6440040 04E5FE05 BFAD9881
	v_perm_b32 v57, s14, 0x26190d01, v57                       // 0000001ACA18: D6440039 04E5FE0E 26190D01
	v_and_or_b32 v13, v13, s15, 0x3020100                      // 0000001ACA24: D657000D 03FC1F0D 03020100
	v_lshrrev_b32_e32 v56, 1, v56                              // 0000001ACA30: 32707081
	v_lshrrev_b32_e32 v14, 1, v14                              // 0000001ACA34: 321C1C81
	v_perm_b32 v72, s5, 0xbfad9881, v65                        // 0000001ACA38: D6440048 0505FE05 BFAD9881
	v_perm_b32 v65, s14, 0x26190d01, v65                       // 0000001ACA44: D6440041 0505FE0E 26190D01
	v_perm_b32 v13, v57, v64, v13                              // 0000001ACA50: D644000D 04368139
	v_and_or_b32 v56, v56, s15, 0x3020100                      // 0000001ACA58: D6570038 03FC1F38 03020100
	v_perm_b32 v66, s5, 0xbfad9881, v59                        // 0000001ACA64: D6440042 04EDFE05 BFAD9881
	v_and_b32_e32 v67, 0x7070707, v58                          // 0000001ACA70: 368674FF 07070707
	v_perm_b32 v59, s14, 0x26190d01, v59                       // 0000001ACA78: D644003B 04EDFE0E 26190D01
	v_and_or_b32 v14, v14, s15, 0x3020100                      // 0000001ACA84: D657000E 03FC1F0E 03020100
	v_lshrrev_b32_e32 v58, 1, v58                              // 0000001ACA90: 32747481
	v_perm_b32 v56, v65, v72, v56                              // 0000001ACA94: D6440038 04E29141
	s_waitcnt vmcnt(11)                                        // 0000001ACA9C: BF892FF7
	v_dot4_i32_i8 v17, v13, v17, 0                             // 0000001ACAA0: CC164011 7A02230D
	s_waitcnt vmcnt(10)                                        // 0000001ACAA8: BF892BF7
	v_dot4_i32_i8 v21, v13, v21, 0                             // 0000001ACAAC: CC164015 7A022B0D
	s_waitcnt vmcnt(9)                                         // 0000001ACAB4: BF8927F7
	v_dot4_i32_i8 v25, v13, v25, 0                             // 0000001ACAB8: CC164019 7A02330D
	s_waitcnt vmcnt(8)                                         // 0000001ACAC0: BF8923F7
	v_dot4_i32_i8 v13, v13, v29, 0                             // 0000001ACAC4: CC16400D 7A023B0D
	v_ashrrev_i32_e32 v60, 4, v15                              // 0000001ACACC: 34781E84
	v_and_b32_e32 v61, 0x7070707, v15                          // 0000001ACAD0: 367A1EFF 07070707
	v_lshrrev_b32_e32 v15, 1, v15                              // 0000001ACAD8: 321E1E81
	v_perm_b32 v57, s5, 0xbfad9881, v67                        // 0000001ACADC: D6440039 050DFE05 BFAD9881
	v_perm_b32 v64, s14, 0x26190d01, v67                       // 0000001ACAE8: D6440040 050DFE0E 26190D01
	v_perm_b32 v14, v59, v66, v14                              // 0000001ACAF4: D644000E 043A853B
	v_and_or_b32 v58, v58, s15, 0x3020100                      // 0000001ACAFC: D657003A 03FC1F3A 03020100
	s_waitcnt vmcnt(7)                                         // 0000001ACB08: BF891FF7
	v_dot4_i32_i8 v17, v56, v33, v17                           // 0000001ACB0C: CC164011 7C464338
	s_waitcnt vmcnt(6)                                         // 0000001ACB14: BF891BF7
	v_dot4_i32_i8 v21, v56, v37, v21                           // 0000001ACB18: CC164015 7C564B38
	s_waitcnt vmcnt(5)                                         // 0000001ACB20: BF8917F7
	v_dot4_i32_i8 v25, v56, v41, v25                           // 0000001ACB24: CC164019 7C665338
	s_waitcnt vmcnt(4)                                         // 0000001ACB2C: BF8913F7
	v_dot4_i32_i8 v13, v56, v45, v13                           // 0000001ACB30: CC16400D 7C365B38
	v_perm_b32 v68, s5, 0xbfad9881, v61                        // 0000001ACB38: D6440044 04F5FE05 BFAD9881
	v_and_b32_e32 v69, 0x7070707, v60                          // 0000001ACB44: 368A78FF 07070707
	v_perm_b32 v61, s14, 0x26190d01, v61                       // 0000001ACB4C: D644003D 04F5FE0E 26190D01
	v_and_or_b32 v15, v15, s15, 0x3020100                      // 0000001ACB58: D657000F 03FC1F0F 03020100
	v_lshrrev_b32_e32 v60, 1, v60                              // 0000001ACB64: 32787881
	v_perm_b32 v29, v64, v57, v58                              // 0000001ACB68: D644001D 04EA7340
	v_dot4_i32_i8 v17, v14, v18, v17                           // 0000001ACB70: CC164011 7C46250E
	v_dot4_i32_i8 v18, v14, v22, v21                           // 0000001ACB78: CC164012 7C562D0E
	v_dot4_i32_i8 v21, v14, v26, v25                           // 0000001ACB80: CC164015 7C66350E
	v_dot4_i32_i8 v13, v14, v30, v13                           // 0000001ACB88: CC16400D 7C363D0E
	v_ashrrev_i32_e32 v62, 4, v16                              // 0000001ACB90: 347C2084
	v_and_b32_e32 v63, 0x7070707, v16                          // 0000001ACB94: 367E20FF 07070707
	v_lshrrev_b32_e32 v16, 1, v16                              // 0000001ACB9C: 32202081
	v_perm_b32 v59, s5, 0xbfad9881, v69                        // 0000001ACBA0: D644003B 0515FE05 BFAD9881
	v_perm_b32 v66, s14, 0x26190d01, v69                       // 0000001ACBAC: D6440042 0515FE0E 26190D01
	v_perm_b32 v15, v61, v68, v15                              // 0000001ACBB8: D644000F 043E893D
	v_and_or_b32 v60, v60, s15, 0x3020100                      // 0000001ACBC0: D657003C 03FC1F3C 03020100
	v_dot4_i32_i8 v17, v29, v34, v17                           // 0000001ACBCC: CC164011 7C46451D
	v_dot4_i32_i8 v18, v29, v38, v18                           // 0000001ACBD4: CC164012 7C4A4D1D
	v_dot4_i32_i8 v21, v29, v42, v21                           // 0000001ACBDC: CC164015 7C56551D
	v_dot4_i32_i8 v13, v29, v46, v13                           // 0000001ACBE4: CC16400D 7C365D1D
	v_perm_b32 v70, s5, 0xbfad9881, v63                        // 0000001ACBEC: D6440046 04FDFE05 BFAD9881
	v_and_b32_e32 v71, 0x7070707, v62                          // 0000001ACBF8: 368E7CFF 07070707
	v_perm_b32 v63, s14, 0x26190d01, v63                       // 0000001ACC00: D644003F 04FDFE0E 26190D01
	v_and_or_b32 v16, v16, s15, 0x3020100                      // 0000001ACC0C: D6570010 03FC1F10 03020100
	v_lshrrev_b32_e32 v62, 1, v62                              // 0000001ACC18: 327C7C81
	v_perm_b32 v22, v66, v59, v60                              // 0000001ACC1C: D6440016 04F27742
	v_dot4_i32_i8 v17, v15, v19, v17                           // 0000001ACC24: CC164011 7C46270F
	v_dot4_i32_i8 v18, v15, v23, v18                           // 0000001ACC2C: CC164012 7C4A2F0F
	v_dot4_i32_i8 v19, v15, v27, v21                           // 0000001ACC34: CC164013 7C56370F
	v_dot4_i32_i8 v13, v15, v31, v13                           // 0000001ACC3C: CC16400D 7C363F0F
	v_lshlrev_b32_e32 v55, 4, v55                              // 0000001ACC44: 306E6E84
	v_perm_b32 v61, s5, 0xbfad9881, v71                        // 0000001ACC48: D644003D 051DFE05 BFAD9881
	v_perm_b32 v67, s14, 0x26190d01, v71                       // 0000001ACC54: D6440043 051DFE0E 26190D01
	v_perm_b32 v16, v63, v70, v16                              // 0000001ACC60: D6440010 04428D3F
	v_and_or_b32 v14, v62, s15, 0x3020100                      // 0000001ACC68: D657000E 03FC1F3E 03020100
	v_dot4_i32_i8 v17, v22, v35, v17                           // 0000001ACC74: CC164011 7C464716
	v_dot4_i32_i8 v18, v22, v39, v18                           // 0000001ACC7C: CC164012 7C4A4F16
	v_dot4_i32_i8 v19, v22, v43, v19                           // 0000001ACC84: CC164013 7C4E5716
	v_dot4_i32_i8 v13, v22, v47, v13                           // 0000001ACC8C: CC16400D 7C365F16
	v_and_or_b32 v15, v55, 48, v50                             // 0000001ACC94: D657000F 04C96137
	v_perm_b32 v14, v67, v61, v14                              // 0000001ACC9C: D644000E 043A7B43
	v_dot4_i32_i8 v17, v16, v20, v17                           // 0000001ACCA4: CC164011 7C462910
	v_dot4_i32_i8 v18, v16, v24, v18                           // 0000001ACCAC: CC164012 7C4A3110
	v_dot4_i32_i8 v19, v16, v28, v19                           // 0000001ACCB4: CC164013 7C4E3910
	v_dot4_i32_i8 v13, v16, v32, v13                           // 0000001ACCBC: CC16400D 7C364110
	v_subrev_nc_u32_e32 v15, 32, v15                           // 0000001ACCC4: 4E1E1EA0
	v_dot4_i32_i8 v16, v14, v36, v17                           // 0000001ACCC8: CC164010 7C46490E
	v_dot4_i32_i8 v17, v14, v40, v18                           // 0000001ACCD0: CC164011 7C4A510E
	v_dot4_i32_i8 v18, v14, v44, v19                           // 0000001ACCD8: CC164012 7C4E590E
	v_dot4_i32_i8 v13, v14, v48, v13                           // 0000001ACCE0: CC16400D 7C36610E
	s_waitcnt vmcnt(1)                                         // 0000001ACCE8: BF8907F7
	v_fma_mix_f32 v19, v49, v53, neg(0) op_sel_hi:[1,0,0]      // 0000001ACCEC: CC200013 8A026B31
	v_mul_lo_u32 v14, v16, v15                                 // 0000001ACCF4: D72C000E 02021F10
	v_mul_lo_u32 v16, v17, v15                                 // 0000001ACCFC: D72C0010 02021F11
	v_mul_lo_u32 v17, v18, v15                                 // 0000001ACD04: D72C0011 02021F12
	v_mul_lo_u32 v13, v13, v15                                 // 0000001ACD0C: D72C000D 02021F0D
	v_fma_mix_f32 v15, v49, v51, neg(0) op_sel_hi:[1,0,0]      // 0000001ACD14: CC20000F 8A026731
	v_fma_mix_f32 v18, v49, v52, neg(0) op_sel_hi:[1,0,0]      // 0000001ACD1C: CC200012 8A026931
	s_waitcnt vmcnt(0)                                         // 0000001ACD24: BF8903F7
	v_fma_mix_f32 v20, v49, v54, neg(0) op_sel_hi:[1,0,0]      // 0000001ACD28: CC200014 8A026D31
	v_cvt_f32_i32_e32 v14, v14                                 // 0000001ACD30: 7E1C0B0E
	v_cvt_f32_i32_e32 v16, v16                                 // 0000001ACD34: 7E200B10
	v_cvt_f32_i32_e32 v17, v17                                 // 0000001ACD38: 7E220B11
	v_cvt_f32_i32_e32 v13, v13                                 // 0000001ACD3C: 7E1A0B0D
	v_add_nc_u32_e32 v2, 4, v2                                 // 0000001ACD40: 4A040484
	v_fmac_f32_e32 v0, v15, v14                                // 0000001ACD44: 56001D0F
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACD48: BF870214
	v_dual_fmac_f32 v6, v18, v16 :: v_dual_fmac_f32 v5, v19, v17// 0000001ACD4C: C8002112 06042313
	v_fmac_f32_e32 v3, v20, v13                                // 0000001ACD54: 56061B14
	s_cbranch_scc0 65240                                       // 0000001ACD58: BFA1FED8 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0xbc>
	s_branch 4                                                 // 0000001ACD5C: BFA00004 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x570>
	v_dual_mov_b32 v3, 0 :: v_dual_mov_b32 v6, 0               // 0000001ACD60: CA100080 03060080
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v0, 0               // 0000001ACD68: CA100080 05000080
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000001ACD70: BF870121
	v_dual_mov_b32 v2, v0 :: v_dual_mov_b32 v7, v6             // 0000001ACD74: CA100100 02060106
	s_mov_b32 s2, 0x76543210                                   // 0000001ACD7C: BE8200FF 76543210
	v_dual_mov_b32 v8, v5 :: v_dual_mov_b32 v9, v3             // 0000001ACD84: CA100105 08080103
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001ACD8C: BF870192
	v_permlanex16_b32 v2, v2, s2, 0xfedcba98                   // 0000001ACD90: D65C0002 03FC0502 FEDCBA98
	v_permlanex16_b32 v7, v7, s2, 0xfedcba98                   // 0000001ACD9C: D65C0007 03FC0507 FEDCBA98
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACDA8: BF870213
	v_permlanex16_b32 v8, v8, s2, 0xfedcba98                   // 0000001ACDAC: D65C0008 03FC0508 FEDCBA98
	v_permlanex16_b32 v9, v9, s2, 0xfedcba98                   // 0000001ACDB8: D65C0009 03FC0509 FEDCBA98
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACDC4: BF870214
	v_add_f32_e32 v0, v0, v2                                   // 0000001ACDC8: 06000500
	v_add_f32_e32 v2, v6, v7                                   // 0000001ACDCC: 06040F06
	s_mov_b32 s2, exec_lo                                      // 0000001ACDD0: BE82007E
	v_add_f32_e32 v5, v5, v8                                   // 0000001ACDD4: 060A1105
	v_add_f32_e32 v3, v3, v9                                   // 0000001ACDD8: 06061303
	v_mov_b32_dpp v6, v0 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001ACDDC: 7E0C02FA FF016800
	v_mov_b32_dpp v7, v2 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001ACDE4: 7E0E02FA FF016802
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACDEC: BF870214
	v_mov_b32_dpp v8, v5 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001ACDF0: 7E1002FA FF016805
	v_mov_b32_dpp v9, v3 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001ACDF8: 7E1202FA FF016803
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001ACE00: BF870194
	v_add_f32_e32 v0, v0, v6                                   // 0000001ACE04: 06000D00
	v_dual_add_f32 v2, v2, v7 :: v_dual_add_f32 v5, v5, v8     // 0000001ACE08: C9080F02 02041105
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001ACE10: BF870193
	v_add_f32_e32 v3, v3, v9                                   // 0000001ACE14: 06061303
	v_mov_b32_dpp v6, v0 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001ACE18: 7E0C02FA FF016400
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACE20: BF870213
	v_mov_b32_dpp v7, v2 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001ACE24: 7E0E02FA FF016402
	v_mov_b32_dpp v8, v5 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001ACE2C: 7E1002FA FF016405
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACE34: BF870214
	v_mov_b32_dpp v9, v3 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001ACE38: 7E1202FA FF016403
	v_add_f32_e32 v0, v0, v6                                   // 0000001ACE40: 06000D00
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ACE44: BF870092
	v_dual_add_f32 v2, v2, v7 :: v_dual_add_f32 v3, v3, v9     // 0000001ACE48: C9080F02 02021303
	v_mov_b32_dpp v7, v2 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001ACE50: 7E0E02FA FF016202
	v_add_f32_e32 v6, v5, v8                                   // 0000001ACE58: 060C1105
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACE5C: BF870214
	v_mov_b32_dpp v5, v0 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001ACE60: 7E0A02FA FF016200
	v_mov_b32_dpp v9, v3 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001ACE68: 7E1202FA FF016203
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001ACE70: BF870212
	v_dual_add_f32 v0, v0, v5 :: v_dual_add_f32 v5, v2, v7     // 0000001ACE74: C9080B00 00040F02
	v_mov_b32_dpp v8, v6 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001ACE7C: 7E1002FA FF016206
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001ACE84: BF870191
	v_dual_add_f32 v7, v6, v8 :: v_dual_add_f32 v8, v3, v9     // 0000001ACE88: C9081106 07081303
	v_mov_b32_dpp v3, v0 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001ACE90: 7E0602FA FF016100
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001ACE98: BF870194
	v_mov_b32_dpp v6, v5 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001ACE9C: 7E0C02FA FF016105
	v_mov_b32_dpp v9, v7 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001ACEA4: 7E1202FA FF016107
	s_delay_alu instid0(VALU_DEP_4)                            // 0000001ACEAC: BF870004
	v_mov_b32_dpp v10, v8 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001ACEB0: 7E1402FA FF016108
	v_cmpx_eq_u32_e32 0, v4                                    // 0000001ACEB8: 7D940880
	s_cbranch_execz 39                                         // 0000001ACEBC: BFA50027 <_ZN9act_panelL3dotILi4EEEvPK12block_iq4_xsPKjPfiii+0x75c>
	v_ashrrev_i32_e32 v2, 31, v1                               // 0000001ACEC0: 3404029F
	s_ashr_i32 s7, s6, 31                                      // 0000001ACEC4: 86079F06
	v_dual_add_f32 v11, v8, v10 :: v_dual_add_f32 v12, v7, v9  // 0000001ACEC8: C9081508 0B0C1307
	v_add_f32_e32 v6, v5, v6                                   // 0000001ACED0: 060C0D05
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000001ACED4: BF870123
	v_lshlrev_b64 v[1:2], 2, v[1:2]                            // 0000001ACED8: D73C0001 02020282
	v_add_f32_e32 v0, v0, v3                                   // 0000001ACEE0: 06000700
	v_add_co_u32 v1, vcc_lo, s0, v1                            // 0000001ACEE4: D7006A01 02020200
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 0000001ACEEC: BF8704A1
	v_add_co_ci_u32_e64 v2, null, s1, v2, vcc_lo               // 0000001ACEF0: D5207C02 01AA0401
	s_lshl_b64 s[0:1], s[6:7], 2                               // 0000001ACEF8: 84808206
	v_add_co_u32 v7, vcc_lo, v1, s0                            // 0000001ACEFC: D7006A07 02000101
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001ACF04: BF870111
	v_add_co_ci_u32_e64 v8, null, s1, v2, vcc_lo               // 0000001ACF08: D5207C08 01AA0401
	v_add_co_u32 v4, vcc_lo, v7, s0                            // 0000001ACF10: D7006A04 02000107
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001ACF18: BF870111
	v_add_co_ci_u32_e64 v5, null, s1, v8, vcc_lo               // 0000001ACF1C: D5207C05 01AA1001
	v_add_co_u32 v9, vcc_lo, v4, s0                            // 0000001ACF24: D7006A09 02000104
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001ACF2C: BF870001
	v_add_co_ci_u32_e64 v10, null, s1, v5, vcc_lo              // 0000001ACF30: D5207C0A 01AA0A01
	s_clause 0x3                                               // 0000001ACF38: BF850003
	global_store_b32 v[1:2], v0, off                           // 0000001ACF3C: DC6A0000 007C0001
	global_store_b32 v[7:8], v6, off                           // 0000001ACF44: DC6A0000 007C0607
	global_store_b32 v[4:5], v12, off                          // 0000001ACF4C: DC6A0000 007C0C04
	global_store_b32 v[9:10], v11, off                         // 0000001ACF54: DC6A0000 007C0B09
	s_endpgm                                                   // 0000001ACF5C: BFB00000
		...
