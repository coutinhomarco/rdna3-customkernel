
mmvq.hsaco:	file format elf64-amdgpu
	.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"

Disassembly of section .text:

00000000001ad100 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii>:
	s_clause 0x2                                               // 0000001AD100: BF850002
	s_load_b128 s[4:7], s[0:1], 0x18                           // 0000001AD104: F4080100 F8000018
	s_load_b128 s[8:11], s[0:1], null                          // 0000001AD10C: F4080200 F8000000
	s_load_b64 s[2:3], s[0:1], 0x10                            // 0000001AD114: F4040080 F8000010
	v_lshrrev_b32_e32 v1, 5, v0                                // 0000001AD11C: 32020085
	v_and_b32_e32 v4, 31, v0                                   // 0000001AD120: 3608009F
	s_delay_alu instid0(VALU_DEP_2)                            // 0000001AD124: BF870002
	v_lshl_or_b32 v1, s15, 2, v1                               // 0000001AD128: D6560001 0405040F
	s_waitcnt lgkmcnt(0)                                       // 0000001AD130: BF89FC07
	s_cmp_lt_i32 s4, 1                                         // 0000001AD134: BF048104
	s_cbranch_scc1 358                                         // 0000001AD138: BFA20166 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x5d4>
	v_and_b32_e32 v3, 7, v0                                    // 0000001AD13C: 36060087
	v_dual_mov_b32 v7, 0 :: v_dual_lshlrev_b32 v2, 2, v0       // 0000001AD140: CA220080 07020082
	v_lshrrev_b32_e32 v5, 3, v4                                // 0000001AD148: 320A0883
	v_lshlrev_b32_e32 v6, 2, v4                                // 0000001AD14C: 300C0882
	v_bfe_u32 v8, v0, 1, 2                                     // 0000001AD150: D6100008 02090300
	v_lshlrev_b32_e32 v0, 2, v3                                // 0000001AD158: 30000682
	v_and_b32_e32 v9, 4, v2                                    // 0000001AD15C: 36120484
	v_lshlrev_b32_e32 v10, 1, v3                               // 0000001AD160: 30140681
	v_mad_u64_u32 v[2:3], null, s5, v1, v[5:6]                 // 0000001AD164: D6FE7C02 04160205
	v_lshlrev_b32_e32 v12, 2, v6                               // 0000001AD16C: 30180C82
	v_dual_mov_b32 v6, 0 :: v_dual_lshlrev_b32 v13, 2, v4      // 0000001AD170: CA220080 060C0882
	v_mov_b32_e32 v5, 0                                        // 0000001AD178: 7E0A0280
	v_mov_b32_e32 v3, 0                                        // 0000001AD17C: 7E060280
	v_dual_mov_b32 v0, 0 :: v_dual_lshlrev_b32 v11, 2, v0      // 0000001AD180: CA220080 000A0082
	s_mov_b32 s1, 0                                            // 0000001AD188: BE810080
	s_mul_i32 s7, s4, 0x240                                    // 0000001AD18C: 9607FF04 00000240
	s_mul_i32 s12, s4, 0x360                                   // 0000001AD194: 960CFF04 00000360
	s_mul_i32 s13, s4, 0x480                                   // 0000001AD19C: 960DFF04 00000480
	s_mul_i32 s14, s4, 0x120                                   // 0000001AD1A4: 960EFF04 00000120
	s_mov_b32 s5, 0xf6eaddcf                                   // 0000001AD1AC: BE8500FF F6EADDCF
	s_mov_b32 s15, 0x71594535                                  // 0000001AD1B4: BE8F00FF 71594535
	s_mov_b32 s16, 0x4040404                                   // 0000001AD1BC: BE9000FF 04040404
	s_mov_b32 s0, s1                                           // 0000001AD1C4: BE800001
	s_delay_alu instid0(SALU_CYCLE_1)                          // 0000001AD1C8: BF870009
	s_lshl_b64 s[18:19], s[0:1], 2                             // 0000001AD1CC: 84928200
	s_mov_b32 s21, s1                                          // 0000001AD1D0: BE950001
	s_add_u32 s18, s10, s18                                    // 0000001AD1D4: 8012120A
	s_addc_u32 s19, s11, s19                                   // 0000001AD1D8: 8213130B
	s_add_i32 s20, s14, s0                                     // 0000001AD1DC: 8114000E
	v_mad_i64_i32 v[22:23], null, 0x88, v2, s[8:9]             // 0000001AD1E0: D6FF7C16 002204FF 00000088
	s_lshl_b64 s[20:21], s[20:21], 2                           // 0000001AD1EC: 84948214
	s_clause 0x2                                               // 0000001AD1F0: BF850002
	global_load_b128 v[14:17], v12, s[18:19]                   // 0000001AD1F4: DC5E0000 0E12000C
	global_load_b128 v[18:21], v12, s[18:19] offset:512        // 0000001AD1FC: DC5E0200 1212000C
	global_load_b32 v58, v13, s[18:19] offset:1024             // 0000001AD204: DC520400 3A12000D
	s_add_u32 s18, s10, s20                                    // 0000001AD20C: 8012140A
	s_mov_b32 s23, s1                                          // 0000001AD210: BE970001
	s_addc_u32 s19, s11, s21                                   // 0000001AD214: 8213150B
	s_add_i32 s22, s7, s0                                      // 0000001AD218: 81160007
	s_mov_b32 s25, s1                                          // 0000001AD21C: BE990001
	s_lshl_b64 s[20:21], s[22:23], 2                           // 0000001AD220: 84948216
	v_add_co_u32 v30, vcc_lo, v22, v8                          // 0000001AD224: D7006A1E 02021116
	s_add_u32 s20, s10, s20                                    // 0000001AD22C: 8014140A
	s_addc_u32 s21, s11, s21                                   // 0000001AD230: 8215150B
	s_add_i32 s24, s12, s0                                     // 0000001AD234: 8118000C
	v_add_co_ci_u32_e64 v31, null, 0, v23, vcc_lo              // 0000001AD238: D5207C1F 01AA2E80
	s_lshl_b64 s[22:23], s[24:25], 2                           // 0000001AD240: 84968218
	v_add_co_u32 v32, vcc_lo, v22, v11                         // 0000001AD244: D7006A20 02021716
	s_add_u32 s22, s10, s22                                    // 0000001AD24C: 8016160A
	s_mov_b32 s27, s1                                          // 0000001AD250: BE9B0001
	v_add_co_ci_u32_e64 v33, null, 0, v23, vcc_lo              // 0000001AD254: D5207C21 01AA2E80
	s_addc_u32 s23, s11, s23                                   // 0000001AD25C: 8217170B
	s_add_i32 s26, s13, s0                                     // 0000001AD260: 811A000D
	global_load_b32 v59, v[22:23], off                         // 0000001AD264: DC520000 3B7C0016
	s_lshl_b64 s[24:25], s[26:27], 2                           // 0000001AD26C: 8498821A
	s_clause 0x1                                               // 0000001AD270: BF850001
	global_load_u8 v60, v[30:31], off offset:4                 // 0000001AD274: DC420004 3C7C001E
	global_load_b128 v[30:33], v[32:33], off offset:8          // 0000001AD27C: DC5E0008 1E7C0020
	s_add_u32 s24, s10, s24                                    // 0000001AD284: 8018180A
	s_addc_u32 s25, s11, s25                                   // 0000001AD288: 8219190B
	s_clause 0xb                                               // 0000001AD28C: BF85000B
	global_load_b128 v[50:53], v12, s[24:25]                   // 0000001AD290: DC5E0000 3218000C
	global_load_b128 v[54:57], v12, s[24:25] offset:512        // 0000001AD298: DC5E0200 3618000C
	global_load_b32 v61, v13, s[18:19] offset:1024             // 0000001AD2A0: DC520400 3D12000D
	global_load_b32 v62, v13, s[20:21] offset:1024             // 0000001AD2A8: DC520400 3E14000D
	global_load_b32 v63, v13, s[22:23] offset:1024             // 0000001AD2B0: DC520400 3F16000D
	global_load_b32 v64, v13, s[24:25] offset:1024             // 0000001AD2B8: DC520400 4018000D
	global_load_b128 v[22:25], v12, s[18:19]                   // 0000001AD2C0: DC5E0000 1612000C
	global_load_b128 v[26:29], v12, s[18:19] offset:512        // 0000001AD2C8: DC5E0200 1A12000C
	global_load_b128 v[34:37], v12, s[20:21]                   // 0000001AD2D0: DC5E0000 2214000C
	global_load_b128 v[38:41], v12, s[20:21] offset:512        // 0000001AD2D8: DC5E0200 2614000C
	global_load_b128 v[42:45], v12, s[22:23]                   // 0000001AD2E0: DC5E0000 2A16000C
	global_load_b128 v[46:49], v12, s[22:23] offset:512        // 0000001AD2E8: DC5E0200 2E16000C
	s_add_i32 s4, s4, -1                                       // 0000001AD2F0: 8104C104
	s_addk_i32 s0, 0x120                                       // 0000001AD2F4: B7800120
	s_cmp_eq_u32 s4, 0                                         // 0000001AD2F8: BF068004
	s_waitcnt vmcnt(14)                                        // 0000001AD2FC: BF893BF7
	v_lshrrev_b32_e32 v65, 16, v59                             // 0000001AD300: 32827690
	s_waitcnt vmcnt(13)                                        // 0000001AD304: BF8937F7
	v_bfe_u32 v60, v60, v9, 4                                  // 0000001AD308: D610003C 0212133C
	s_waitcnt vmcnt(12)                                        // 0000001AD310: BF8933F7
	v_ashrrev_i32_e32 v66, 4, v30                              // 0000001AD314: 34843C84
	s_waitcnt vmcnt(9)                                         // 0000001AD318: BF8927F7
	v_fma_mix_f32 v61, v59, v61, neg(0) op_sel_hi:[1,0,0]      // 0000001AD31C: CC20003D 8A027B3B
	v_and_b32_e32 v67, 0x7070707, v30                          // 0000001AD324: 36863CFF 07070707
	v_lshrrev_b32_e32 v30, 1, v30                              // 0000001AD32C: 323C3C81
	v_lshrrev_b32_e32 v65, v10, v65                            // 0000001AD330: 3282830A
	v_and_b32_e32 v75, 0x7070707, v66                          // 0000001AD334: 369684FF 07070707
	v_lshrrev_b32_e32 v66, 1, v66                              // 0000001AD33C: 32848481
	v_perm_b32 v74, s5, 0xbfad9881, v67                        // 0000001AD340: D644004A 050DFE05 BFAD9881
	v_perm_b32 v67, s15, 0x26190d01, v67                       // 0000001AD34C: D6440043 050DFE0F 26190D01
	v_and_or_b32 v30, v30, s16, 0x3020100                      // 0000001AD358: D657001E 03FC211E 03020100
	v_ashrrev_i32_e32 v68, 4, v31                              // 0000001AD364: 34883E84
	v_and_b32_e32 v69, 0x7070707, v31                          // 0000001AD368: 368A3EFF 07070707
	v_lshrrev_b32_e32 v31, 1, v31                              // 0000001AD370: 323E3E81
	v_lshlrev_b32_e32 v65, 4, v65                              // 0000001AD374: 30828284
	v_perm_b32 v82, s5, 0xbfad9881, v75                        // 0000001AD378: D6440052 052DFE05 BFAD9881
	v_perm_b32 v75, s15, 0x26190d01, v75                       // 0000001AD384: D644004B 052DFE0F 26190D01
	v_perm_b32 v30, v67, v74, v30                              // 0000001AD390: D644001E 047A9543
	v_and_or_b32 v66, v66, s16, 0x3020100                      // 0000001AD398: D6570042 03FC2142 03020100
	v_perm_b32 v76, s5, 0xbfad9881, v69                        // 0000001AD3A4: D644004C 0515FE05 BFAD9881
	v_and_b32_e32 v77, 0x7070707, v68                          // 0000001AD3B0: 369A88FF 07070707
	v_perm_b32 v69, s15, 0x26190d01, v69                       // 0000001AD3B8: D6440045 0515FE0F 26190D01
	v_and_or_b32 v31, v31, s16, 0x3020100                      // 0000001AD3C4: D657001F 03FC211F 03020100
	v_lshrrev_b32_e32 v68, 1, v68                              // 0000001AD3D0: 32888881
	v_and_or_b32 v60, v65, 48, v60                             // 0000001AD3D4: D657003C 04F16141
	v_perm_b32 v65, v75, v82, v66                              // 0000001AD3DC: D6440041 050AA54B
	v_dot4_i32_i8 v14, v30, v14, 0                             // 0000001AD3E4: CC16400E 7A021D1E
	s_waitcnt vmcnt(5)                                         // 0000001AD3EC: BF8917F7
	v_dot4_i32_i8 v22, v30, v22, 0                             // 0000001AD3F0: CC164016 7A022D1E
	s_waitcnt vmcnt(3)                                         // 0000001AD3F8: BF890FF7
	v_dot4_i32_i8 v34, v30, v34, 0                             // 0000001AD3FC: CC164022 7A02451E
	s_waitcnt vmcnt(1)                                         // 0000001AD404: BF8907F7
	v_dot4_i32_i8 v42, v30, v42, 0                             // 0000001AD408: CC16402A 7A02551E
	v_dot4_i32_i8 v30, v30, v50, 0                             // 0000001AD410: CC16401E 7A02651E
	v_ashrrev_i32_e32 v70, 4, v32                              // 0000001AD418: 348C4084
	v_and_b32_e32 v71, 0x7070707, v32                          // 0000001AD41C: 368E40FF 07070707
	v_lshrrev_b32_e32 v32, 1, v32                              // 0000001AD424: 32404081
	v_perm_b32 v67, s5, 0xbfad9881, v77                        // 0000001AD428: D6440043 0535FE05 BFAD9881
	v_perm_b32 v74, s15, 0x26190d01, v77                       // 0000001AD434: D644004A 0535FE0F 26190D01
	v_perm_b32 v31, v69, v76, v31                              // 0000001AD440: D644001F 047E9945
	v_and_or_b32 v68, v68, s16, 0x3020100                      // 0000001AD448: D6570044 03FC2144 03020100
	v_dot4_i32_i8 v14, v65, v18, v14                           // 0000001AD454: CC16400E 7C3A2541
	v_dot4_i32_i8 v18, v65, v26, v22                           // 0000001AD45C: CC164012 7C5A3541
	v_dot4_i32_i8 v22, v65, v38, v34                           // 0000001AD464: CC164016 7C8A4D41
	s_waitcnt vmcnt(0)                                         // 0000001AD46C: BF8903F7
	v_dot4_i32_i8 v26, v65, v46, v42                           // 0000001AD470: CC16401A 7CAA5D41
	v_dot4_i32_i8 v30, v65, v54, v30                           // 0000001AD478: CC16401E 7C7A6D41
	v_perm_b32 v78, s5, 0xbfad9881, v71                        // 0000001AD480: D644004E 051DFE05 BFAD9881
	v_and_b32_e32 v79, 0x7070707, v70                          // 0000001AD48C: 369E8CFF 07070707
	v_perm_b32 v71, s15, 0x26190d01, v71                       // 0000001AD494: D6440047 051DFE0F 26190D01
	v_and_or_b32 v32, v32, s16, 0x3020100                      // 0000001AD4A0: D6570020 03FC2120 03020100
	v_lshrrev_b32_e32 v70, 1, v70                              // 0000001AD4AC: 328C8C81
	v_perm_b32 v66, v74, v67, v68                              // 0000001AD4B0: D6440042 0512874A
	v_dot4_i32_i8 v14, v31, v15, v14                           // 0000001AD4B8: CC16400E 7C3A1F1F
	v_dot4_i32_i8 v15, v31, v23, v18                           // 0000001AD4C0: CC16400F 7C4A2F1F
	v_dot4_i32_i8 v18, v31, v35, v22                           // 0000001AD4C8: CC164012 7C5A471F
	v_dot4_i32_i8 v22, v31, v43, v26                           // 0000001AD4D0: CC164016 7C6A571F
	v_dot4_i32_i8 v23, v31, v51, v30                           // 0000001AD4D8: CC164017 7C7A671F
	v_ashrrev_i32_e32 v72, 4, v33                              // 0000001AD4E0: 34904284
	v_and_b32_e32 v73, 0x7070707, v33                          // 0000001AD4E4: 369242FF 07070707
	v_lshrrev_b32_e32 v33, 1, v33                              // 0000001AD4EC: 32424281
	v_perm_b32 v69, s5, 0xbfad9881, v79                        // 0000001AD4F0: D6440045 053DFE05 BFAD9881
	v_perm_b32 v76, s15, 0x26190d01, v79                       // 0000001AD4FC: D644004C 053DFE0F 26190D01
	v_perm_b32 v32, v71, v78, v32                              // 0000001AD508: D6440020 04829D47
	v_and_or_b32 v70, v70, s16, 0x3020100                      // 0000001AD510: D6570046 03FC2146 03020100
	v_dot4_i32_i8 v14, v66, v19, v14                           // 0000001AD51C: CC16400E 7C3A2742
	v_dot4_i32_i8 v15, v66, v27, v15                           // 0000001AD524: CC16400F 7C3E3742
	v_dot4_i32_i8 v18, v66, v39, v18                           // 0000001AD52C: CC164012 7C4A4F42
	v_dot4_i32_i8 v19, v66, v47, v22                           // 0000001AD534: CC164013 7C5A5F42
	v_dot4_i32_i8 v22, v66, v55, v23                           // 0000001AD53C: CC164016 7C5E6F42
	v_perm_b32 v80, s5, 0xbfad9881, v73                        // 0000001AD544: D6440050 0525FE05 BFAD9881
	v_and_b32_e32 v81, 0x7070707, v72                          // 0000001AD550: 36A290FF 07070707
	v_perm_b32 v73, s15, 0x26190d01, v73                       // 0000001AD558: D6440049 0525FE0F 26190D01
	v_and_or_b32 v33, v33, s16, 0x3020100                      // 0000001AD564: D6570021 03FC2121 03020100
	v_lshrrev_b32_e32 v72, 1, v72                              // 0000001AD570: 32909081
	v_perm_b32 v67, v76, v69, v70                              // 0000001AD574: D6440043 051A8B4C
	v_dot4_i32_i8 v14, v32, v16, v14                           // 0000001AD57C: CC16400E 7C3A2120
	v_dot4_i32_i8 v15, v32, v24, v15                           // 0000001AD584: CC16400F 7C3E3120
	v_dot4_i32_i8 v16, v32, v36, v18                           // 0000001AD58C: CC164010 7C4A4920
	v_dot4_i32_i8 v18, v32, v44, v19                           // 0000001AD594: CC164012 7C4E5920
	v_dot4_i32_i8 v19, v32, v52, v22                           // 0000001AD59C: CC164013 7C5A6920
	v_perm_b32 v71, s5, 0xbfad9881, v81                        // 0000001AD5A4: D6440047 0545FE05 BFAD9881
	v_perm_b32 v77, s15, 0x26190d01, v81                       // 0000001AD5B0: D644004D 0545FE0F 26190D01
	v_perm_b32 v33, v73, v80, v33                              // 0000001AD5BC: D6440021 0486A149
	v_and_or_b32 v72, v72, s16, 0x3020100                      // 0000001AD5C4: D6570048 03FC2148 03020100
	v_dot4_i32_i8 v14, v67, v20, v14                           // 0000001AD5D0: CC16400E 7C3A2943
	v_dot4_i32_i8 v15, v67, v28, v15                           // 0000001AD5D8: CC16400F 7C3E3943
	v_dot4_i32_i8 v16, v67, v40, v16                           // 0000001AD5E0: CC164010 7C425143
	v_dot4_i32_i8 v18, v67, v48, v18                           // 0000001AD5E8: CC164012 7C4A6143
	v_dot4_i32_i8 v19, v67, v56, v19                           // 0000001AD5F0: CC164013 7C4E7143
	v_perm_b32 v68, v77, v71, v72                              // 0000001AD5F8: D6440044 05228F4D
	v_dot4_i32_i8 v14, v33, v17, v14                           // 0000001AD600: CC16400E 7C3A2321
	v_dot4_i32_i8 v15, v33, v25, v15                           // 0000001AD608: CC16400F 7C3E3321
	v_dot4_i32_i8 v16, v33, v37, v16                           // 0000001AD610: CC164010 7C424B21
	v_dot4_i32_i8 v17, v33, v45, v18                           // 0000001AD618: CC164011 7C4A5B21
	v_dot4_i32_i8 v18, v33, v53, v19                           // 0000001AD620: CC164012 7C4E6B21
	v_subrev_nc_u32_e32 v60, 32, v60                           // 0000001AD628: 4E7878A0
	v_dot4_i32_i8 v14, v68, v21, v14                           // 0000001AD62C: CC16400E 7C3A2B44
	v_dot4_i32_i8 v15, v68, v29, v15                           // 0000001AD634: CC16400F 7C3E3B44
	v_dot4_i32_i8 v16, v68, v41, v16                           // 0000001AD63C: CC164010 7C425344
	v_dot4_i32_i8 v17, v68, v49, v17                           // 0000001AD644: CC164011 7C466344
	v_dot4_i32_i8 v18, v68, v57, v18                           // 0000001AD64C: CC164012 7C4A7344
	v_mul_lo_u32 v14, v14, v60                                 // 0000001AD654: D72C000E 0202790E
	v_mul_lo_u32 v15, v15, v60                                 // 0000001AD65C: D72C000F 0202790F
	v_mul_lo_u32 v16, v16, v60                                 // 0000001AD664: D72C0010 02027910
	v_mul_lo_u32 v17, v17, v60                                 // 0000001AD66C: D72C0011 02027911
	v_mul_lo_u32 v18, v18, v60                                 // 0000001AD674: D72C0012 02027912
	v_fma_mix_f32 v58, v59, v58, neg(0) op_sel_hi:[1,0,0]      // 0000001AD67C: CC20003A 8A02753B
	v_fma_mix_f32 v19, v59, v62, neg(0) op_sel_hi:[1,0,0]      // 0000001AD684: CC200013 8A027D3B
	v_fma_mix_f32 v20, v59, v63, neg(0) op_sel_hi:[1,0,0]      // 0000001AD68C: CC200014 8A027F3B
	v_fma_mix_f32 v21, v59, v64, neg(0) op_sel_hi:[1,0,0]      // 0000001AD694: CC200015 8A02813B
	v_cvt_f32_i32_e32 v14, v14                                 // 0000001AD69C: 7E1C0B0E
	v_cvt_f32_i32_e32 v15, v15                                 // 0000001AD6A0: 7E1E0B0F
	v_cvt_f32_i32_e32 v16, v16                                 // 0000001AD6A4: 7E200B10
	v_cvt_f32_i32_e32 v17, v17                                 // 0000001AD6A8: 7E220B11
	v_cvt_f32_i32_e32 v18, v18                                 // 0000001AD6AC: 7E240B12
	v_add_nc_u32_e32 v2, 4, v2                                 // 0000001AD6B0: 4A040484
	v_dual_fmac_f32 v7, v58, v14 :: v_dual_fmac_f32 v6, v61, v15// 0000001AD6B4: C8001D3A 07061F3D
	v_fmac_f32_e32 v5, v19, v16                                // 0000001AD6BC: 560A2113
	s_delay_alu instid0(VALU_DEP_4)                            // 0000001AD6C0: BF870004
	v_dual_fmac_f32 v3, v20, v17 :: v_dual_fmac_f32 v0, v21, v18// 0000001AD6C4: C8002314 03002515
	s_cbranch_scc0 65214                                       // 0000001AD6CC: BFA1FEBE <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0xc8>
	s_branch 5                                                 // 0000001AD6D0: BFA00005 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x5e8>
	v_dual_mov_b32 v0, 0 :: v_dual_mov_b32 v3, 0               // 0000001AD6D4: CA100080 00020080
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v6, 0               // 0000001AD6DC: CA100080 05060080
	v_mov_b32_e32 v7, 0                                        // 0000001AD6E4: 7E0E0280
	v_mbcnt_lo_u32_b32 v2, -1, 0                               // 0000001AD6E8: D71F0002 020100C1
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_3)// 0000001AD6F0: BF8701C1
	v_bfi_b32 v11, v2, 0, 32                                   // 0000001AD6F4: D612000B 02810102
	v_xor_b32_e32 v8, 16, v2                                   // 0000001AD6FC: 3A100490
	v_xor_b32_e32 v9, 8, v2                                    // 0000001AD700: 3A120488
	v_xor_b32_e32 v14, 1, v2                                   // 0000001AD704: 3A1C0481
	v_cmp_lt_u32_e32 vcc_lo, v8, v11                           // 0000001AD708: 7C921708
	v_cndmask_b32_e32 v8, v2, v8, vcc_lo                       // 0000001AD70C: 02101102
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000001AD710: BF8700A4
	v_cmp_lt_u32_e32 vcc_lo, v9, v11                           // 0000001AD714: 7C921709
	v_cndmask_b32_e32 v9, v2, v9, vcc_lo                       // 0000001AD718: 02121302
	v_lshlrev_b32_e32 v9, 2, v9                                // 0000001AD71C: 30121282
	s_delay_alu instid0(VALU_DEP_4)                            // 0000001AD720: BF870004
	v_lshlrev_b32_e32 v8, 2, v8                                // 0000001AD724: 30101082
	ds_bpermute_b32 v10, v8, v7                                // 0000001AD728: DACC0000 0A000708
	s_waitcnt lgkmcnt(0)                                       // 0000001AD730: BF89FC07
	v_add_f32_e32 v10, v7, v10                                 // 0000001AD734: 06141507
	v_xor_b32_e32 v7, 4, v2                                    // 0000001AD738: 3A0E0484
	ds_bpermute_b32 v12, v9, v10                               // 0000001AD73C: DACC0000 0C000A09
	v_cmp_lt_u32_e32 vcc_lo, v7, v11                           // 0000001AD744: 7C921707
	v_cndmask_b32_e32 v7, v2, v7, vcc_lo                       // 0000001AD748: 020E0F02
	s_waitcnt lgkmcnt(0)                                       // 0000001AD74C: BF89FC07
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AD750: BF870001
	v_dual_add_f32 v12, v10, v12 :: v_dual_lshlrev_b32 v7, 2, v7// 0000001AD754: C922190A 0C060E82
	v_xor_b32_e32 v10, 2, v2                                   // 0000001AD75C: 3A140482
	ds_bpermute_b32 v13, v7, v12                               // 0000001AD760: DACC0000 0D000C07
	v_cmp_lt_u32_e32 vcc_lo, v10, v11                          // 0000001AD768: 7C92170A
	v_cndmask_b32_e32 v10, v2, v10, vcc_lo                     // 0000001AD76C: 02141502
	v_cmp_lt_u32_e32 vcc_lo, v14, v11                          // 0000001AD770: 7C92170E
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_3) | instid1(VALU_DEP_2)// 0000001AD774: BF870142
	v_lshlrev_b32_e32 v10, 2, v10                              // 0000001AD778: 30141482
	v_cndmask_b32_e32 v2, v2, v14, vcc_lo                      // 0000001AD77C: 02041D02
	v_cmp_eq_u32_e32 vcc_lo, 0, v4                             // 0000001AD780: 7C940880
	s_waitcnt lgkmcnt(0)                                       // 0000001AD784: BF89FC07
	v_dual_add_f32 v12, v12, v13 :: v_dual_lshlrev_b32 v11, 2, v2// 0000001AD788: C9221B0C 0C0A0482
	ds_bpermute_b32 v13, v10, v12                              // 0000001AD790: DACC0000 0D000C0A
	s_waitcnt lgkmcnt(0)                                       // 0000001AD798: BF89FC07
	v_add_f32_e32 v12, v12, v13                                // 0000001AD79C: 06181B0C
	ds_bpermute_b32 v13, v11, v12                              // 0000001AD7A0: DACC0000 0D000C0B
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001AD7A8: BE81206A
	s_cbranch_execz 13                                         // 0000001AD7AC: BFA5000D <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x6e4>
	v_ashrrev_i32_e32 v2, 31, v1                               // 0000001AD7B0: 3404029F
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_2)// 0000001AD7B4: BF870131
	v_lshlrev_b64 v[14:15], 2, v[1:2]                          // 0000001AD7B8: D73C000E 02020282
	s_waitcnt lgkmcnt(0)                                       // 0000001AD7C0: BF89FC07
	v_add_f32_e32 v2, v12, v13                                 // 0000001AD7C4: 06041B0C
	v_add_co_u32 v14, s0, s2, v14                              // 0000001AD7C8: D700000E 02021C02
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AD7D0: BF870001
	v_add_co_ci_u32_e64 v15, null, s3, v15, s0                 // 0000001AD7D4: D5207C0F 00021E03
	global_store_b32 v[14:15], v2, off                         // 0000001AD7DC: DC6A0000 007C020E
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001AD7E4: 8C7E017E
	ds_bpermute_b32 v2, v8, v6                                 // 0000001AD7E8: DACC0000 02000608
	s_waitcnt lgkmcnt(0)                                       // 0000001AD7F0: BF89FC07
	v_add_f32_e32 v2, v6, v2                                   // 0000001AD7F4: 06040506
	ds_bpermute_b32 v4, v9, v2                                 // 0000001AD7F8: DACC0000 04000209
	s_waitcnt lgkmcnt(0)                                       // 0000001AD800: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD804: 06040902
	ds_bpermute_b32 v4, v7, v2                                 // 0000001AD808: DACC0000 04000207
	s_waitcnt lgkmcnt(0)                                       // 0000001AD810: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD814: 06040902
	ds_bpermute_b32 v4, v10, v2                                // 0000001AD818: DACC0000 0400020A
	s_waitcnt lgkmcnt(0)                                       // 0000001AD820: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD824: 06040902
	ds_bpermute_b32 v4, v11, v2                                // 0000001AD828: DACC0000 0400020B
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001AD830: BE81206A
	s_cbranch_execz 14                                         // 0000001AD834: BFA5000E <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x770>
	v_add_nc_u32_e32 v12, s6, v1                               // 0000001AD838: 4A180206
	s_waitcnt lgkmcnt(0)                                       // 0000001AD83C: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD840: 06040902
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD844: BF870092
	v_ashrrev_i32_e32 v13, 31, v12                             // 0000001AD848: 341A189F
	v_lshlrev_b64 v[12:13], 2, v[12:13]                        // 0000001AD84C: D73C000C 02021882
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD854: BF870091
	v_add_co_u32 v12, s0, s2, v12                              // 0000001AD858: D700000C 02021802
	v_add_co_ci_u32_e64 v13, null, s3, v13, s0                 // 0000001AD860: D5207C0D 00021A03
	global_store_b32 v[12:13], v2, off                         // 0000001AD868: DC6A0000 007C020C
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001AD870: 8C7E017E
	ds_bpermute_b32 v2, v8, v5                                 // 0000001AD874: DACC0000 02000508
	s_waitcnt lgkmcnt(0)                                       // 0000001AD87C: BF89FC07
	v_add_f32_e32 v2, v5, v2                                   // 0000001AD880: 06040505
	ds_bpermute_b32 v4, v9, v2                                 // 0000001AD884: DACC0000 04000209
	s_waitcnt lgkmcnt(0)                                       // 0000001AD88C: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD890: 06040902
	ds_bpermute_b32 v4, v7, v2                                 // 0000001AD894: DACC0000 04000207
	s_waitcnt lgkmcnt(0)                                       // 0000001AD89C: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD8A0: 06040902
	ds_bpermute_b32 v4, v10, v2                                // 0000001AD8A4: DACC0000 0400020A
	s_waitcnt lgkmcnt(0)                                       // 0000001AD8AC: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD8B0: 06040902
	ds_bpermute_b32 v4, v11, v2                                // 0000001AD8B4: DACC0000 0400020B
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001AD8BC: BE81206A
	s_cbranch_execz 15                                         // 0000001AD8C0: BFA5000F <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x800>
	v_lshl_add_u32 v5, s6, 1, v1                               // 0000001AD8C4: D6460005 04050206
	s_waitcnt lgkmcnt(0)                                       // 0000001AD8CC: BF89FC07
	v_add_f32_e32 v2, v2, v4                                   // 0000001AD8D0: 06040902
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD8D4: BF870092
	v_ashrrev_i32_e32 v6, 31, v5                               // 0000001AD8D8: 340C0A9F
	v_lshlrev_b64 v[5:6], 2, v[5:6]                            // 0000001AD8DC: D73C0005 02020A82
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD8E4: BF870091
	v_add_co_u32 v5, s0, s2, v5                                // 0000001AD8E8: D7000005 02020A02
	v_add_co_ci_u32_e64 v6, null, s3, v6, s0                   // 0000001AD8F0: D5207C06 00020C03
	global_store_b32 v[5:6], v2, off                           // 0000001AD8F8: DC6A0000 007C0205
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001AD900: 8C7E017E
	ds_bpermute_b32 v2, v8, v3                                 // 0000001AD904: DACC0000 02000308
	s_waitcnt lgkmcnt(0)                                       // 0000001AD90C: BF89FC07
	v_add_f32_e32 v2, v3, v2                                   // 0000001AD910: 06040503
	ds_bpermute_b32 v3, v9, v2                                 // 0000001AD914: DACC0000 03000209
	s_waitcnt lgkmcnt(0)                                       // 0000001AD91C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001AD920: 06040702
	ds_bpermute_b32 v3, v7, v2                                 // 0000001AD924: DACC0000 03000207
	s_waitcnt lgkmcnt(0)                                       // 0000001AD92C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001AD930: 06040702
	ds_bpermute_b32 v3, v10, v2                                // 0000001AD934: DACC0000 0300020A
	s_waitcnt lgkmcnt(0)                                       // 0000001AD93C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001AD940: 06040702
	ds_bpermute_b32 v3, v11, v2                                // 0000001AD944: DACC0000 0300020B
	s_and_saveexec_b32 s1, vcc_lo                              // 0000001AD94C: BE81206A
	s_cbranch_execz 15                                         // 0000001AD950: BFA5000F <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x890>
	v_mad_u64_u32 v[4:5], null, s6, 3, v[1:2]                  // 0000001AD954: D6FE7C04 04050606
	s_waitcnt lgkmcnt(0)                                       // 0000001AD95C: BF89FC07
	v_add_f32_e32 v2, v2, v3                                   // 0000001AD960: 06040702
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD964: BF870092
	v_ashrrev_i32_e32 v5, 31, v4                               // 0000001AD968: 340A089F
	v_lshlrev_b64 v[4:5], 2, v[4:5]                            // 0000001AD96C: D73C0004 02020882
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD974: BF870091
	v_add_co_u32 v4, s0, s2, v4                                // 0000001AD978: D7000004 02020802
	v_add_co_ci_u32_e64 v5, null, s3, v5, s0                   // 0000001AD980: D5207C05 00020A03
	global_store_b32 v[4:5], v2, off                           // 0000001AD988: DC6A0000 007C0204
	s_or_b32 exec_lo, exec_lo, s1                              // 0000001AD990: 8C7E017E
	ds_bpermute_b32 v2, v8, v0                                 // 0000001AD994: DACC0000 02000008
	s_waitcnt lgkmcnt(0)                                       // 0000001AD99C: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001AD9A0: 06000500
	ds_bpermute_b32 v2, v9, v0                                 // 0000001AD9A4: DACC0000 02000009
	s_waitcnt lgkmcnt(0)                                       // 0000001AD9AC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001AD9B0: 06000500
	ds_bpermute_b32 v2, v7, v0                                 // 0000001AD9B4: DACC0000 02000007
	s_waitcnt lgkmcnt(0)                                       // 0000001AD9BC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001AD9C0: 06000500
	ds_bpermute_b32 v2, v10, v0                                // 0000001AD9C4: DACC0000 0200000A
	s_waitcnt lgkmcnt(0)                                       // 0000001AD9CC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001AD9D0: 06000500
	ds_bpermute_b32 v2, v11, v0                                // 0000001AD9D4: DACC0000 0200000B
	s_and_saveexec_b32 s0, vcc_lo                              // 0000001AD9DC: BE80206A
	s_cbranch_execz 15                                         // 0000001AD9E0: BFA5000F <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x920>
	v_lshl_add_u32 v3, s6, 2, v1                               // 0000001AD9E4: D6460003 04050406
	s_waitcnt lgkmcnt(0)                                       // 0000001AD9EC: BF89FC07
	v_add_f32_e32 v0, v0, v2                                   // 0000001AD9F0: 06000500
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD9F4: BF870092
	v_ashrrev_i32_e32 v4, 31, v3                               // 0000001AD9F8: 3408069F
	v_lshlrev_b64 v[3:4], 2, v[3:4]                            // 0000001AD9FC: D73C0003 02020682
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001ADA04: BF870091
	v_add_co_u32 v3, vcc_lo, s2, v3                            // 0000001ADA08: D7006A03 02020602
	v_add_co_ci_u32_e64 v4, null, s3, v4, vcc_lo               // 0000001ADA10: D5207C04 01AA0803
	global_store_b32 v[3:4], v0, off                           // 0000001ADA18: DC6A0000 007C0003
	s_endpgm                                                   // 0000001ADA20: BFB00000
