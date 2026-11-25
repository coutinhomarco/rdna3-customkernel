
mmvq.hsaco:	file format elf64-amdgpu
	.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"

Disassembly of section .text:

00000000001ad000 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii>:
	s_clause 0x2                                               // 0000001AD000: BF850002
	s_load_b128 s[4:7], s[0:1], 0x18                           // 0000001AD004: F4080100 F8000018
	s_load_b128 s[8:11], s[0:1], null                          // 0000001AD00C: F4080200 F8000000
	s_load_b64 s[0:1], s[0:1], 0x10                            // 0000001AD014: F4040000 F8000010
	v_lshrrev_b32_e32 v1, 5, v0                                // 0000001AD01C: 32020085
	v_and_b32_e32 v4, 31, v0                                   // 0000001AD020: 3608009F
	s_delay_alu instid0(VALU_DEP_2)                            // 0000001AD024: BF870002
	v_lshl_or_b32 v1, s15, 2, v1                               // 0000001AD028: D6560001 0405040F
	s_waitcnt lgkmcnt(0)                                       // 0000001AD030: BF89FC07
	s_cmp_lt_i32 s4, 1                                         // 0000001AD034: BF048104
	s_cbranch_scc1 368                                         // 0000001AD038: BFA20170 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x5fc>
	v_and_b32_e32 v3, 7, v0                                    // 0000001AD03C: 36060087
	v_lshlrev_b32_e32 v2, 2, v0                                // 0000001AD040: 30040082
	v_lshrrev_b32_e32 v5, 3, v4                                // 0000001AD044: 320A0883
	v_bfe_u32 v8, v0, 1, 2                                     // 0000001AD048: D6100008 02090300
	v_mov_b32_e32 v0, 0                                        // 0000001AD050: 7E000280
	v_lshlrev_b32_e32 v6, 2, v3                                // 0000001AD054: 300C0682
	v_lshlrev_b32_e32 v7, 2, v4                                // 0000001AD058: 300E0882
	v_lshlrev_b32_e32 v10, 1, v3                               // 0000001AD05C: 30140681
	v_lshlrev_b32_e32 v13, 2, v4                               // 0000001AD060: 301A0882
	s_mov_b32 s3, 0                                            // 0000001AD064: BE830080
	s_mul_i32 s7, s4, 0x240                                    // 0000001AD068: 9607FF04 00000240
	v_dual_mov_b32 v7, 0 :: v_dual_lshlrev_b32 v12, 2, v7      // 0000001AD070: CA220080 070C0E82
	v_and_b32_e32 v9, 4, v2                                    // 0000001AD078: 36120484
	v_mad_u64_u32 v[2:3], null, s5, v1, v[5:6]                 // 0000001AD07C: D6FE7C02 04160205
	v_mov_b32_e32 v5, 0                                        // 0000001AD084: 7E0A0280
	v_mov_b32_e32 v3, 0                                        // 0000001AD088: 7E060280
	v_dual_mov_b32 v6, 0 :: v_dual_lshlrev_b32 v11, 2, v6      // 0000001AD08C: CA220080 060A0C82
	s_mul_i32 s12, s4, 0x360                                   // 0000001AD094: 960CFF04 00000360
	s_mul_i32 s13, s4, 0x480                                   // 0000001AD09C: 960DFF04 00000480
	s_mul_i32 s14, s4, 0x120                                   // 0000001AD0A4: 960EFF04 00000120
	s_mov_b32 s5, 0xf6eaddcf                                   // 0000001AD0AC: BE8500FF F6EADDCF
	s_mov_b32 s15, 0x71594535                                  // 0000001AD0B4: BE8F00FF 71594535
	s_mov_b32 s16, 0x4040404                                   // 0000001AD0BC: BE9000FF 04040404
	s_mov_b32 s2, s3                                           // 0000001AD0C4: BE820003
	v_mad_i64_i32 v[22:23], null, 0x88, v2, s[8:9]             // 0000001AD0C8: D6FF7C16 002204FF 00000088
	s_lshl_b64 s[18:19], s[2:3], 2                             // 0000001AD0D4: 84928202
	s_mov_b32 s21, s3                                          // 0000001AD0D8: BE950003
	s_add_u32 s18, s10, s18                                    // 0000001AD0DC: 8012120A
	s_addc_u32 s19, s11, s19                                   // 0000001AD0E0: 8213130B
	s_add_i32 s20, s14, s2                                     // 0000001AD0E4: 8114020E
	s_clause 0x1                                               // 0000001AD0E8: BF850001
	global_load_b128 v[14:17], v12, s[18:19]                   // 0000001AD0EC: DC5E0000 0E12000C
	global_load_b128 v[18:21], v12, s[18:19] offset:512        // 0000001AD0F4: DC5E0200 1212000C
	s_lshl_b64 s[20:21], s[20:21], 2                           // 0000001AD0FC: 84948214
	v_add_co_u32 v30, vcc_lo, v22, v8                          // 0000001AD100: D7006A1E 02021116
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000001AD108: BF8700A1
	v_add_co_ci_u32_e64 v31, null, 0, v23, vcc_lo              // 0000001AD10C: D5207C1F 01AA2E80
	v_add_co_u32 v32, vcc_lo, v22, v11                         // 0000001AD114: D7006A20 02021716
	v_add_co_ci_u32_e64 v33, null, 0, v23, vcc_lo              // 0000001AD11C: D5207C21 01AA2E80
	s_clause 0x2                                               // 0000001AD124: BF850002
	global_load_b32 v59, v[22:23], off                         // 0000001AD128: DC520000 3B7C0016
	global_load_u8 v60, v[30:31], off offset:4                 // 0000001AD130: DC420004 3C7C001E
	global_load_b128 v[30:33], v[32:33], off offset:8          // 0000001AD138: DC5E0008 1E7C0020
	global_load_b32 v58, v13, s[18:19] offset:1024             // 0000001AD140: DC520400 3A12000D
	s_add_u32 s18, s10, s20                                    // 0000001AD148: 8012140A
	s_mov_b32 s23, s3                                          // 0000001AD14C: BE970003
	s_addc_u32 s19, s11, s21                                   // 0000001AD150: 8213150B
	s_add_i32 s22, s7, s2                                      // 0000001AD154: 81160207
	s_mov_b32 s25, s3                                          // 0000001AD158: BE990003
	s_lshl_b64 s[20:21], s[22:23], 2                           // 0000001AD15C: 84948216
	s_mov_b32 s27, s3                                          // 0000001AD160: BE9B0003
	s_add_u32 s20, s10, s20                                    // 0000001AD164: 8014140A
	s_addc_u32 s21, s11, s21                                   // 0000001AD168: 8215150B
	s_add_i32 s24, s12, s2                                     // 0000001AD16C: 8118020C
	s_clause 0x1                                               // 0000001AD170: BF850001
	global_load_b128 v[22:25], v12, s[18:19]                   // 0000001AD174: DC5E0000 1612000C
	global_load_b128 v[26:29], v12, s[18:19] offset:512        // 0000001AD17C: DC5E0200 1A12000C
	s_lshl_b64 s[22:23], s[24:25], 2                           // 0000001AD184: 84968218
	s_clause 0x1                                               // 0000001AD188: BF850001
	global_load_b128 v[34:37], v12, s[20:21]                   // 0000001AD18C: DC5E0000 2214000C
	global_load_b128 v[38:41], v12, s[20:21] offset:512        // 0000001AD194: DC5E0200 2614000C
	s_add_u32 s22, s10, s22                                    // 0000001AD19C: 8016160A
	s_addc_u32 s23, s11, s23                                   // 0000001AD1A0: 8217170B
	s_add_i32 s26, s13, s2                                     // 0000001AD1A4: 811A020D
	s_clause 0x1                                               // 0000001AD1A8: BF850001
	global_load_b128 v[42:45], v12, s[22:23]                   // 0000001AD1AC: DC5E0000 2A16000C
	global_load_b128 v[46:49], v12, s[22:23] offset:512        // 0000001AD1B4: DC5E0200 2E16000C
	s_lshl_b64 s[24:25], s[26:27], 2                           // 0000001AD1BC: 8498821A
	s_delay_alu instid0(SALU_CYCLE_1)                          // 0000001AD1C0: BF870009
	s_add_u32 s24, s10, s24                                    // 0000001AD1C4: 8018180A
	s_addc_u32 s25, s11, s25                                   // 0000001AD1C8: 8219190B
	s_clause 0x5                                               // 0000001AD1CC: BF850005
	global_load_b128 v[50:53], v12, s[24:25]                   // 0000001AD1D0: DC5E0000 3218000C
	global_load_b128 v[54:57], v12, s[24:25] offset:512        // 0000001AD1D8: DC5E0200 3618000C
	global_load_b32 v61, v13, s[18:19] offset:1024             // 0000001AD1E0: DC520400 3D12000D
	global_load_b32 v62, v13, s[20:21] offset:1024             // 0000001AD1E8: DC520400 3E14000D
	global_load_b32 v63, v13, s[22:23] offset:1024             // 0000001AD1F0: DC520400 3F16000D
	global_load_b32 v64, v13, s[24:25] offset:1024             // 0000001AD1F8: DC520400 4018000D
	s_add_i32 s4, s4, -1                                       // 0000001AD200: 8104C104
	s_addk_i32 s2, 0x120                                       // 0000001AD204: B7820120
	s_cmp_eq_u32 s4, 0                                         // 0000001AD208: BF068004
	s_waitcnt vmcnt(15)                                        // 0000001AD20C: BF893FF7
	v_lshrrev_b32_e32 v65, 16, v59                             // 0000001AD210: 32827690
	s_waitcnt vmcnt(14)                                        // 0000001AD214: BF893BF7
	v_bfe_u32 v60, v60, v9, 4                                  // 0000001AD218: D610003C 0212133C
	s_waitcnt vmcnt(13)                                        // 0000001AD220: BF8937F7
	v_ashrrev_i32_e32 v66, 4, v30                              // 0000001AD224: 34843C84
	v_and_b32_e32 v67, 0x7070707, v30                          // 0000001AD228: 36863CFF 07070707
	v_lshrrev_b32_e32 v30, 1, v30                              // 0000001AD230: 323C3C81
	v_lshrrev_b32_e32 v65, v10, v65                            // 0000001AD234: 3282830A
	s_waitcnt vmcnt(12)                                        // 0000001AD238: BF8933F7
	v_fma_mix_f32 v58, v59, v58, neg(0) op_sel_hi:[1,0,0]      // 0000001AD23C: CC20003A 8A02753B
	v_and_b32_e32 v75, 0x7070707, v66                          // 0000001AD244: 369684FF 07070707
	v_perm_b32 v74, s5, 0xbfad9881, v67                        // 0000001AD24C: D644004A 050DFE05 BFAD9881
	v_perm_b32 v67, s15, 0x26190d01, v67                       // 0000001AD258: D6440043 050DFE0F 26190D01
	v_and_or_b32 v30, v30, s16, 0x3020100                      // 0000001AD264: D657001E 03FC211E 03020100
	v_lshrrev_b32_e32 v66, 1, v66                              // 0000001AD270: 32848481
	v_ashrrev_i32_e32 v68, 4, v31                              // 0000001AD274: 34883E84
	v_and_b32_e32 v69, 0x7070707, v31                          // 0000001AD278: 368A3EFF 07070707
	v_lshrrev_b32_e32 v31, 1, v31                              // 0000001AD280: 323E3E81
	v_lshlrev_b32_e32 v65, 4, v65                              // 0000001AD284: 30828284
	v_perm_b32 v82, s5, 0xbfad9881, v75                        // 0000001AD288: D6440052 052DFE05 BFAD9881
	v_perm_b32 v75, s15, 0x26190d01, v75                       // 0000001AD294: D644004B 052DFE0F 26190D01
	v_perm_b32 v30, v67, v74, v30                              // 0000001AD2A0: D644001E 047A9543
	v_and_or_b32 v66, v66, s16, 0x3020100                      // 0000001AD2A8: D6570042 03FC2142 03020100
	v_perm_b32 v76, s5, 0xbfad9881, v69                        // 0000001AD2B4: D644004C 0515FE05 BFAD9881
	v_and_b32_e32 v77, 0x7070707, v68                          // 0000001AD2C0: 369A88FF 07070707
	v_perm_b32 v69, s15, 0x26190d01, v69                       // 0000001AD2C8: D6440045 0515FE0F 26190D01
	v_and_or_b32 v31, v31, s16, 0x3020100                      // 0000001AD2D4: D657001F 03FC211F 03020100
	v_lshrrev_b32_e32 v68, 1, v68                              // 0000001AD2E0: 32888881
	v_and_or_b32 v60, v65, 48, v60                             // 0000001AD2E4: D657003C 04F16141
	v_perm_b32 v65, v75, v82, v66                              // 0000001AD2EC: D6440041 050AA54B
	v_dot4_i32_i8 v14, v30, v14, 0                             // 0000001AD2F4: CC16400E 7A021D1E
	s_waitcnt vmcnt(11)                                        // 0000001AD2FC: BF892FF7
	v_dot4_i32_i8 v22, v30, v22, 0                             // 0000001AD300: CC164016 7A022D1E
	s_waitcnt vmcnt(9)                                         // 0000001AD308: BF8927F7
	v_dot4_i32_i8 v34, v30, v34, 0                             // 0000001AD30C: CC164022 7A02451E
	s_waitcnt vmcnt(7)                                         // 0000001AD314: BF891FF7
	v_dot4_i32_i8 v42, v30, v42, 0                             // 0000001AD318: CC16402A 7A02551E
	s_waitcnt vmcnt(5)                                         // 0000001AD320: BF8917F7
	v_dot4_i32_i8 v30, v30, v50, 0                             // 0000001AD324: CC16401E 7A02651E
	v_ashrrev_i32_e32 v70, 4, v32                              // 0000001AD32C: 348C4084
	v_and_b32_e32 v71, 0x7070707, v32                          // 0000001AD330: 368E40FF 07070707
	v_lshrrev_b32_e32 v32, 1, v32                              // 0000001AD338: 32404081
	v_perm_b32 v67, s5, 0xbfad9881, v77                        // 0000001AD33C: D6440043 0535FE05 BFAD9881
	v_perm_b32 v74, s15, 0x26190d01, v77                       // 0000001AD348: D644004A 0535FE0F 26190D01
	v_perm_b32 v31, v69, v76, v31                              // 0000001AD354: D644001F 047E9945
	v_and_or_b32 v68, v68, s16, 0x3020100                      // 0000001AD35C: D6570044 03FC2144 03020100
	v_dot4_i32_i8 v14, v65, v18, v14                           // 0000001AD368: CC16400E 7C3A2541
	v_dot4_i32_i8 v18, v65, v26, v22                           // 0000001AD370: CC164012 7C5A3541
	v_dot4_i32_i8 v22, v65, v38, v34                           // 0000001AD378: CC164016 7C8A4D41
	v_dot4_i32_i8 v26, v65, v46, v42                           // 0000001AD380: CC16401A 7CAA5D41
	s_waitcnt vmcnt(4)                                         // 0000001AD388: BF8913F7
	v_dot4_i32_i8 v30, v65, v54, v30                           // 0000001AD38C: CC16401E 7C7A6D41
	v_perm_b32 v78, s5, 0xbfad9881, v71                        // 0000001AD394: D644004E 051DFE05 BFAD9881
	v_and_b32_e32 v79, 0x7070707, v70                          // 0000001AD3A0: 369E8CFF 07070707
	v_perm_b32 v71, s15, 0x26190d01, v71                       // 0000001AD3A8: D6440047 051DFE0F 26190D01
	v_and_or_b32 v32, v32, s16, 0x3020100                      // 0000001AD3B4: D6570020 03FC2120 03020100
	v_lshrrev_b32_e32 v70, 1, v70                              // 0000001AD3C0: 328C8C81
	v_perm_b32 v66, v74, v67, v68                              // 0000001AD3C4: D6440042 0512874A
	v_dot4_i32_i8 v14, v31, v15, v14                           // 0000001AD3CC: CC16400E 7C3A1F1F
	v_dot4_i32_i8 v15, v31, v23, v18                           // 0000001AD3D4: CC16400F 7C4A2F1F
	v_dot4_i32_i8 v18, v31, v35, v22                           // 0000001AD3DC: CC164012 7C5A471F
	v_dot4_i32_i8 v22, v31, v43, v26                           // 0000001AD3E4: CC164016 7C6A571F
	v_dot4_i32_i8 v23, v31, v51, v30                           // 0000001AD3EC: CC164017 7C7A671F
	v_ashrrev_i32_e32 v72, 4, v33                              // 0000001AD3F4: 34904284
	v_and_b32_e32 v73, 0x7070707, v33                          // 0000001AD3F8: 369242FF 07070707
	v_lshrrev_b32_e32 v33, 1, v33                              // 0000001AD400: 32424281
	v_perm_b32 v69, s5, 0xbfad9881, v79                        // 0000001AD404: D6440045 053DFE05 BFAD9881
	v_perm_b32 v76, s15, 0x26190d01, v79                       // 0000001AD410: D644004C 053DFE0F 26190D01
	v_perm_b32 v32, v71, v78, v32                              // 0000001AD41C: D6440020 04829D47
	v_and_or_b32 v70, v70, s16, 0x3020100                      // 0000001AD424: D6570046 03FC2146 03020100
	v_dot4_i32_i8 v14, v66, v19, v14                           // 0000001AD430: CC16400E 7C3A2742
	v_dot4_i32_i8 v15, v66, v27, v15                           // 0000001AD438: CC16400F 7C3E3742
	v_dot4_i32_i8 v18, v66, v39, v18                           // 0000001AD440: CC164012 7C4A4F42
	v_dot4_i32_i8 v19, v66, v47, v22                           // 0000001AD448: CC164013 7C5A5F42
	v_dot4_i32_i8 v22, v66, v55, v23                           // 0000001AD450: CC164016 7C5E6F42
	v_perm_b32 v80, s5, 0xbfad9881, v73                        // 0000001AD458: D6440050 0525FE05 BFAD9881
	v_and_b32_e32 v81, 0x7070707, v72                          // 0000001AD464: 36A290FF 07070707
	v_perm_b32 v73, s15, 0x26190d01, v73                       // 0000001AD46C: D6440049 0525FE0F 26190D01
	v_and_or_b32 v33, v33, s16, 0x3020100                      // 0000001AD478: D6570021 03FC2121 03020100
	v_lshrrev_b32_e32 v72, 1, v72                              // 0000001AD484: 32909081
	v_perm_b32 v67, v76, v69, v70                              // 0000001AD488: D6440043 051A8B4C
	v_dot4_i32_i8 v14, v32, v16, v14                           // 0000001AD490: CC16400E 7C3A2120
	v_dot4_i32_i8 v15, v32, v24, v15                           // 0000001AD498: CC16400F 7C3E3120
	v_dot4_i32_i8 v16, v32, v36, v18                           // 0000001AD4A0: CC164010 7C4A4920
	v_dot4_i32_i8 v18, v32, v44, v19                           // 0000001AD4A8: CC164012 7C4E5920
	v_dot4_i32_i8 v19, v32, v52, v22                           // 0000001AD4B0: CC164013 7C5A6920
	v_perm_b32 v71, s5, 0xbfad9881, v81                        // 0000001AD4B8: D6440047 0545FE05 BFAD9881
	v_perm_b32 v77, s15, 0x26190d01, v81                       // 0000001AD4C4: D644004D 0545FE0F 26190D01
	v_perm_b32 v33, v73, v80, v33                              // 0000001AD4D0: D6440021 0486A149
	v_and_or_b32 v72, v72, s16, 0x3020100                      // 0000001AD4D8: D6570048 03FC2148 03020100
	v_dot4_i32_i8 v14, v67, v20, v14                           // 0000001AD4E4: CC16400E 7C3A2943
	v_dot4_i32_i8 v15, v67, v28, v15                           // 0000001AD4EC: CC16400F 7C3E3943
	v_dot4_i32_i8 v16, v67, v40, v16                           // 0000001AD4F4: CC164010 7C425143
	v_dot4_i32_i8 v18, v67, v48, v18                           // 0000001AD4FC: CC164012 7C4A6143
	v_dot4_i32_i8 v19, v67, v56, v19                           // 0000001AD504: CC164013 7C4E7143
	v_perm_b32 v68, v77, v71, v72                              // 0000001AD50C: D6440044 05228F4D
	v_dot4_i32_i8 v14, v33, v17, v14                           // 0000001AD514: CC16400E 7C3A2321
	v_dot4_i32_i8 v15, v33, v25, v15                           // 0000001AD51C: CC16400F 7C3E3321
	v_dot4_i32_i8 v16, v33, v37, v16                           // 0000001AD524: CC164010 7C424B21
	v_dot4_i32_i8 v17, v33, v45, v18                           // 0000001AD52C: CC164011 7C4A5B21
	v_dot4_i32_i8 v18, v33, v53, v19                           // 0000001AD534: CC164012 7C4E6B21
	v_subrev_nc_u32_e32 v60, 32, v60                           // 0000001AD53C: 4E7878A0
	v_dot4_i32_i8 v14, v68, v21, v14                           // 0000001AD540: CC16400E 7C3A2B44
	v_dot4_i32_i8 v15, v68, v29, v15                           // 0000001AD548: CC16400F 7C3E3B44
	v_dot4_i32_i8 v16, v68, v41, v16                           // 0000001AD550: CC164010 7C425344
	v_dot4_i32_i8 v17, v68, v49, v17                           // 0000001AD558: CC164011 7C466344
	v_dot4_i32_i8 v18, v68, v57, v18                           // 0000001AD560: CC164012 7C4A7344
	v_mul_lo_u32 v14, v14, v60                                 // 0000001AD568: D72C000E 0202790E
	v_mul_lo_u32 v15, v15, v60                                 // 0000001AD570: D72C000F 0202790F
	v_mul_lo_u32 v16, v16, v60                                 // 0000001AD578: D72C0010 02027910
	v_mul_lo_u32 v17, v17, v60                                 // 0000001AD580: D72C0011 02027911
	v_mul_lo_u32 v18, v18, v60                                 // 0000001AD588: D72C0012 02027912
	s_waitcnt vmcnt(3)                                         // 0000001AD590: BF890FF7
	v_fma_mix_f32 v61, v59, v61, neg(0) op_sel_hi:[1,0,0]      // 0000001AD594: CC20003D 8A027B3B
	s_waitcnt vmcnt(2)                                         // 0000001AD59C: BF890BF7
	v_fma_mix_f32 v19, v59, v62, neg(0) op_sel_hi:[1,0,0]      // 0000001AD5A0: CC200013 8A027D3B
	s_waitcnt vmcnt(1)                                         // 0000001AD5A8: BF8907F7
	v_fma_mix_f32 v20, v59, v63, neg(0) op_sel_hi:[1,0,0]      // 0000001AD5AC: CC200014 8A027F3B
	s_waitcnt vmcnt(0)                                         // 0000001AD5B4: BF8903F7
	v_fma_mix_f32 v21, v59, v64, neg(0) op_sel_hi:[1,0,0]      // 0000001AD5B8: CC200015 8A02813B
	v_cvt_f32_i32_e32 v14, v14                                 // 0000001AD5C0: 7E1C0B0E
	v_cvt_f32_i32_e32 v15, v15                                 // 0000001AD5C4: 7E1E0B0F
	v_cvt_f32_i32_e32 v16, v16                                 // 0000001AD5C8: 7E200B10
	v_cvt_f32_i32_e32 v17, v17                                 // 0000001AD5CC: 7E220B11
	v_cvt_f32_i32_e32 v18, v18                                 // 0000001AD5D0: 7E240B12
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 0000001AD5D4: BF870224
	v_dual_fmac_f32 v7, v61, v15 :: v_dual_add_nc_u32 v2, 4, v2// 0000001AD5D8: C8201F3D 07020484
	v_fmac_f32_e32 v0, v58, v14                                // 0000001AD5E0: 56001D3A
	v_dual_fmac_f32 v6, v19, v16 :: v_dual_fmac_f32 v5, v20, v17// 0000001AD5E4: C8002113 06042314
	s_delay_alu instid0(VALU_DEP_4)                            // 0000001AD5EC: BF870004
	v_fmac_f32_e32 v3, v21, v18                                // 0000001AD5F0: 56062515
	s_cbranch_scc0 65204                                       // 0000001AD5F4: BFA1FEB4 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0xc8>
	s_branch 5                                                 // 0000001AD5F8: BFA00005 <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x610>
	v_dual_mov_b32 v3, 0 :: v_dual_mov_b32 v6, 0               // 0000001AD5FC: CA100080 03060080
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v0, 0               // 0000001AD604: CA100080 05000080
	v_mov_b32_e32 v7, 0                                        // 0000001AD60C: 7E0E0280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001AD610: BF870112
	v_dual_mov_b32 v2, v0 :: v_dual_mov_b32 v9, v6             // 0000001AD614: CA100100 02080106
	v_dual_mov_b32 v10, v5 :: v_dual_mov_b32 v11, v3           // 0000001AD61C: CA100105 0A0A0103
	s_mov_b32 s2, 0x76543210                                   // 0000001AD624: BE8200FF 76543210
	s_delay_alu instid0(VALU_DEP_2) | instid1(SALU_CYCLE_1)    // 0000001AD62C: BF870482
	v_permlanex16_b32 v2, v2, s2, 0xfedcba98                   // 0000001AD630: D65C0002 03FC0502 FEDCBA98
	s_delay_alu instid0(VALU_DEP_2)                            // 0000001AD63C: BF870002
	v_permlanex16_b32 v10, v10, s2, 0xfedcba98                 // 0000001AD640: D65C000A 03FC050A FEDCBA98
	v_mov_b32_e32 v8, v7                                       // 0000001AD64C: 7E100307
	v_permlanex16_b32 v11, v11, s2, 0xfedcba98                 // 0000001AD650: D65C000B 03FC050B FEDCBA98
	v_permlanex16_b32 v9, v9, s2, 0xfedcba98                   // 0000001AD65C: D65C0009 03FC0509 FEDCBA98
	v_add_f32_e32 v0, v0, v2                                   // 0000001AD668: 06000500
	v_add_f32_e32 v5, v5, v10                                  // 0000001AD66C: 060A1505
	v_permlanex16_b32 v8, v8, s2, 0xfedcba98                   // 0000001AD670: D65C0008 03FC0508 FEDCBA98
	v_add_f32_e32 v3, v3, v11                                  // 0000001AD67C: 06061703
	s_mov_b32 s2, exec_lo                                      // 0000001AD680: BE82007E
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001AD684: BF870193
	v_mov_b32_dpp v10, v5 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001AD688: 7E1402FA FF016805
	v_add_f32_e32 v2, v7, v8                                   // 0000001AD690: 06041107
	s_delay_alu instid0(VALU_DEP_3)                            // 0000001AD694: BF870003
	v_mov_b32_dpp v11, v3 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001AD698: 7E1602FA FF016803
	v_add_f32_e32 v6, v6, v9                                   // 0000001AD6A0: 060C1306
	v_mov_b32_dpp v7, v0 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001AD6A4: 7E0E02FA FF016800
	v_add_f32_e32 v5, v5, v10                                  // 0000001AD6AC: 060A1505
	v_mov_b32_dpp v8, v2 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001AD6B0: 7E1002FA FF016802
	v_add_f32_e32 v3, v3, v11                                  // 0000001AD6B8: 06061703
	v_mov_b32_dpp v9, v6 row_xmask:8 row_mask:0xf bank_mask:0xf// 0000001AD6BC: 7E1202FA FF016806
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000001AD6C4: BF870194
	v_mov_b32_dpp v10, v5 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001AD6C8: 7E1402FA FF016405
	v_mov_b32_dpp v11, v3 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001AD6D0: 7E1602FA FF016403
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD6D8: BF870091
	v_dual_add_f32 v2, v2, v8 :: v_dual_add_f32 v3, v3, v11    // 0000001AD6DC: C9081102 02021703
	v_mov_b32_dpp v8, v2 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001AD6E4: 7E1002FA FF016402
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001AD6EC: BF870112
	v_mov_b32_dpp v11, v3 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001AD6F0: 7E1602FA FF016203
	v_add_f32_e32 v2, v2, v8                                   // 0000001AD6F8: 06041102
	v_add_f32_e32 v8, v5, v10                                  // 0000001AD6FC: 06101505
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000001AD700: BF8700A1
	v_mov_b32_dpp v10, v8 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001AD704: 7E1402FA FF016208
	v_add_f32_e32 v6, v6, v9                                   // 0000001AD70C: 060C1306
	v_mov_b32_dpp v9, v6 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001AD710: 7E1202FA FF016406
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD718: BF870091
	v_add_f32_e32 v6, v6, v9                                   // 0000001AD71C: 060C1306
	v_mov_b32_dpp v9, v6 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001AD720: 7E1202FA FF016206
	v_add_f32_e32 v0, v0, v7                                   // 0000001AD728: 06000F00
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD72C: BF870091
	v_mov_b32_dpp v7, v0 row_xmask:4 row_mask:0xf bank_mask:0xf// 0000001AD730: 7E0E02FA FF016400
	v_add_f32_e32 v0, v0, v7                                   // 0000001AD738: 06000F00
	v_mov_b32_dpp v7, v2 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001AD73C: 7E0E02FA FF016202
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000001AD744: BF870092
	v_mov_b32_dpp v5, v0 row_xmask:2 row_mask:0xf bank_mask:0xf// 0000001AD748: 7E0A02FA FF016200
	v_dual_add_f32 v0, v0, v5 :: v_dual_add_f32 v5, v2, v7     // 0000001AD750: C9080B00 00040F02
	v_add_f32_e32 v7, v6, v9                                   // 0000001AD758: 060E1306
	v_dual_add_f32 v9, v8, v10 :: v_dual_add_f32 v10, v3, v11  // 0000001AD75C: C9081508 090A1703
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001AD764: BF870213
	v_mov_b32_dpp v3, v0 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001AD768: 7E0602FA FF016100
	v_mov_b32_dpp v6, v5 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001AD770: 7E0C02FA FF016105
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000001AD778: BF870214
	v_mov_b32_dpp v8, v7 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001AD77C: 7E1002FA FF016107
	v_mov_b32_dpp v11, v9 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001AD784: 7E1602FA FF016109
	v_mov_b32_dpp v12, v10 row_xmask:1 row_mask:0xf bank_mask:0xf// 0000001AD78C: 7E1802FA FF01610A
	v_cmpx_eq_u32_e32 0, v4                                    // 0000001AD794: 7D940880
	s_cbranch_execz 47                                         // 0000001AD798: BFA5002F <_ZN9act_panelL3dotILi5EEEvPK12block_iq4_xsPKjPfiii+0x858>
	v_ashrrev_i32_e32 v2, 31, v1                               // 0000001AD79C: 3404029F
	s_ashr_i32 s7, s6, 31                                      // 0000001AD7A0: 86079F06
	v_dual_add_f32 v13, v10, v12 :: v_dual_add_f32 v14, v9, v11// 0000001AD7A4: C908190A 0D0E1709
	v_dual_add_f32 v15, v7, v8 :: v_dual_add_f32 v6, v5, v6    // 0000001AD7AC: C9081107 0F060D05
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000001AD7B4: BF870123
	v_lshlrev_b64 v[1:2], 2, v[1:2]                            // 0000001AD7B8: D73C0001 02020282
	v_add_f32_e32 v0, v0, v3                                   // 0000001AD7C0: 06000700
	v_add_co_u32 v1, vcc_lo, s0, v1                            // 0000001AD7C4: D7006A01 02020200
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 0000001AD7CC: BF8704A1
	v_add_co_ci_u32_e64 v2, null, s1, v2, vcc_lo               // 0000001AD7D0: D5207C02 01AA0401
	s_lshl_b64 s[0:1], s[6:7], 2                               // 0000001AD7D8: 84808206
	v_add_co_u32 v9, vcc_lo, v1, s0                            // 0000001AD7DC: D7006A09 02000101
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001AD7E4: BF870111
	v_add_co_ci_u32_e64 v10, null, s1, v2, vcc_lo              // 0000001AD7E8: D5207C0A 01AA0401
	v_add_co_u32 v7, vcc_lo, v9, s0                            // 0000001AD7F0: D7006A07 02000109
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001AD7F8: BF870111
	v_add_co_ci_u32_e64 v8, null, s1, v10, vcc_lo              // 0000001AD7FC: D5207C08 01AA1401
	v_add_co_u32 v4, vcc_lo, v7, s0                            // 0000001AD804: D7006A04 02000107
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000001AD80C: BF870111
	v_add_co_ci_u32_e64 v5, null, s1, v8, vcc_lo               // 0000001AD810: D5207C05 01AA1001
	v_add_co_u32 v11, vcc_lo, v4, s0                           // 0000001AD818: D7006A0B 02000104
	s_delay_alu instid0(VALU_DEP_1)                            // 0000001AD820: BF870001
	v_add_co_ci_u32_e64 v12, null, s1, v5, vcc_lo              // 0000001AD824: D5207C0C 01AA0A01
	s_clause 0x4                                               // 0000001AD82C: BF850004
	global_store_b32 v[1:2], v0, off                           // 0000001AD830: DC6A0000 007C0001
	global_store_b32 v[9:10], v6, off                          // 0000001AD838: DC6A0000 007C0609
	global_store_b32 v[7:8], v15, off                          // 0000001AD840: DC6A0000 007C0F07
	global_store_b32 v[4:5], v14, off                          // 0000001AD848: DC6A0000 007C0E04
	global_store_b32 v[11:12], v13, off                        // 0000001AD850: DC6A0000 007C0D0B
	s_endpgm                                                   // 0000001AD858: BFB00000
