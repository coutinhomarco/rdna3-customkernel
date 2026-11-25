
kernels.hsaco:	file format elf64-amdgpu
	.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1100"

Disassembly of section .text:

00000000000b4300 <_ZN8rdna_ffn16fused_iq4_swigluILi5ELi8ELb1EEEvPK12block_iq4_xsS3_PKjPfiii>:
	s_clause 0x1                                               // 0000000B4300: BF850001
	s_load_b128 s[8:11], s[0:1], 0x20                          // 0000000B4304: F4080200 F8000020
	s_load_b256 s[0:7], s[0:1], null                           // 0000000B430C: F40C0000 F8000000
	v_lshrrev_b32_e32 v6, 6, v0                                // 0000000B4314: 320C0086
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000B4318: BF870001
	v_lshl_or_b32 v1, s15, 2, v6                               // 0000000B431C: D6560001 0419040F
	s_waitcnt lgkmcnt(0)                                       // 0000000B4324: BF89FC07
	s_cmp_lt_i32 s8, 1                                         // 0000000B4328: BF048108
	s_cbranch_scc1 377                                         // 0000000B432C: BFA20179 <_ZN8rdna_ffn16fused_iq4_swigluILi5ELi8ELb1EEEvPK12block_iq4_xsS3_PKjPfiii+0x614>
	v_dual_mov_b32 v3, s1 :: v_dual_and_b32 v2, 32, v0         // 0000000B4330: CA240001 030200A0
	v_dual_mov_b32 v5, s0 :: v_dual_and_b32 v4, 7, v0          // 0000000B4338: CA240000 05040087
	v_bfe_u32 v7, v0, 3, 2                                     // 0000000B4340: D6100007 02090700
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 0000000B4348: BF870223
	v_cmp_eq_u32_e32 vcc_lo, 0, v2                             // 0000000B434C: 7C940480
	v_and_b32_e32 v8, 31, v0                                   // 0000000B4350: 3610009F
	v_dual_mov_b32 v10, 0 :: v_dual_lshlrev_b32 v9, 2, v4      // 0000000B4354: CA220080 0A080882
	v_lshlrev_b32_e32 v13, 1, v4                               // 0000000B435C: 301A0881
	v_cndmask_b32_e32 v3, s3, v3, vcc_lo                       // 0000000B4360: 02060603
	s_delay_alu instid0(VALU_DEP_4)                            // 0000000B4364: BF870004
	v_dual_cndmask_b32 v2, s2, v5 :: v_dual_lshlrev_b32 v15, 2, v8// 0000000B4368: CA620A02 020E1082
	v_mad_u64_u32 v[4:5], null, s9, v1, v[7:8]                 // 0000000B4370: D6FE7C04 041E0209
	v_bfe_u32 v11, v0, 1, 2                                    // 0000000B4378: D610000B 02090300
	v_and_b32_e32 v12, 4, v9                                   // 0000000B4380: 36181284
	v_dual_mov_b32 v7, 0 :: v_dual_lshlrev_b32 v14, 2, v9      // 0000000B4384: CA220080 070E1282
	v_dual_mov_b32 v5, 0 :: v_dual_lshlrev_b32 v16, 2, v8      // 0000000B438C: CA220080 05101082
	v_dual_mov_b32 v9, 0 :: v_dual_mov_b32 v8, 0               // 0000000B4394: CA100080 09080080
	v_lshlrev_b32_e32 v15, 2, v15                              // 0000000B439C: 301E1E82
	s_mov_b32 s13, 0                                           // 0000000B43A0: BE8D0080
	s_mul_i32 s0, s8, 0x240                                    // 0000000B43A4: 9600FF08 00000240
	s_mul_i32 s1, s8, 0x360                                    // 0000000B43AC: 9601FF08 00000360
	s_mul_i32 s2, s8, 0x480                                    // 0000000B43B4: 9602FF08 00000480
	s_mul_i32 s3, s8, 0x120                                    // 0000000B43BC: 9603FF08 00000120
	s_mov_b32 s9, 0xf6eaddcf                                   // 0000000B43C4: BE8900FF F6EADDCF
	s_mov_b32 s11, 0x71594535                                  // 0000000B43CC: BE8B00FF 71594535
	s_mov_b32 s14, 0x4040404                                   // 0000000B43D4: BE8E00FF 04040404
	s_mov_b32 s12, s13                                         // 0000000B43DC: BE8C000D
	v_mad_i64_i32 v[25:26], null, 0x88, v4, v[2:3]             // 0000000B43E0: D6FF7C19 040A08FF 00000088
	s_lshl_b64 s[16:17], s[12:13], 2                           // 0000000B43EC: 8490820C
	s_mov_b32 s19, s13                                         // 0000000B43F0: BE93000D
	s_add_u32 s16, s4, s16                                     // 0000000B43F4: 80101004
	s_addc_u32 s17, s5, s17                                    // 0000000B43F8: 82111105
	s_add_i32 s18, s3, s12                                     // 0000000B43FC: 81120C03
	s_clause 0x1                                               // 0000000B4400: BF850001
	global_load_b128 v[17:20], v15, s[16:17]                   // 0000000B4404: DC5E0000 1110000F
	global_load_b128 v[21:24], v15, s[16:17] offset:512        // 0000000B440C: DC5E0200 1510000F
	s_lshl_b64 s[18:19], s[18:19], 2                           // 0000000B4414: 84928212
	v_add_co_u32 v33, vcc_lo, v25, v11                         // 0000000B4418: D7006A21 02021719
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000B4420: BF870001
	v_add_co_ci_u32_e64 v34, null, 0, v26, vcc_lo              // 0000000B4424: D5207C22 01AA3480
	v_add_co_u32 v35, vcc_lo, v25, v14                         // 0000000B442C: D7006A23 02021D19
	global_load_b32 v62, v[25:26], off                         // 0000000B4434: DC520000 3E7C0019
	v_add_co_ci_u32_e64 v36, null, 0, v26, vcc_lo              // 0000000B443C: D5207C24 01AA3480
	s_clause 0x1                                               // 0000000B4444: BF850001
	global_load_u8 v63, v[33:34], off offset:4                 // 0000000B4448: DC420004 3F7C0021
	global_load_b128 v[33:36], v[35:36], off offset:8          // 0000000B4450: DC5E0008 217C0023
	global_load_b32 v61, v16, s[16:17] offset:1024             // 0000000B4458: DC520400 3D100010
	s_add_u32 s16, s4, s18                                     // 0000000B4460: 80101204
	s_mov_b32 s21, s13                                         // 0000000B4464: BE95000D
	s_addc_u32 s17, s5, s19                                    // 0000000B4468: 82111305
	s_add_i32 s20, s0, s12                                     // 0000000B446C: 81140C00
	s_mov_b32 s23, s13                                         // 0000000B4470: BE97000D
	s_lshl_b64 s[18:19], s[20:21], 2                           // 0000000B4474: 84928214
	s_mov_b32 s25, s13                                         // 0000000B4478: BE99000D
	s_add_u32 s18, s4, s18                                     // 0000000B447C: 80121204
	s_addc_u32 s19, s5, s19                                    // 0000000B4480: 82131305
	s_add_i32 s22, s1, s12                                     // 0000000B4484: 81160C01
	s_clause 0x1                                               // 0000000B4488: BF850001
	global_load_b128 v[25:28], v15, s[16:17]                   // 0000000B448C: DC5E0000 1910000F
	global_load_b128 v[29:32], v15, s[16:17] offset:512        // 0000000B4494: DC5E0200 1D10000F
	s_lshl_b64 s[20:21], s[22:23], 2                           // 0000000B449C: 84948216
	s_clause 0x1                                               // 0000000B44A0: BF850001
	global_load_b128 v[37:40], v15, s[18:19]                   // 0000000B44A4: DC5E0000 2512000F
	global_load_b128 v[41:44], v15, s[18:19] offset:512        // 0000000B44AC: DC5E0200 2912000F
	s_add_u32 s20, s4, s20                                     // 0000000B44B4: 80141404
	s_addc_u32 s21, s5, s21                                    // 0000000B44B8: 82151505
	s_add_i32 s24, s2, s12                                     // 0000000B44BC: 81180C02
	s_clause 0x1                                               // 0000000B44C0: BF850001
	global_load_b128 v[45:48], v15, s[20:21]                   // 0000000B44C4: DC5E0000 2D14000F
	global_load_b128 v[49:52], v15, s[20:21] offset:512        // 0000000B44CC: DC5E0200 3114000F
	s_lshl_b64 s[22:23], s[24:25], 2                           // 0000000B44D4: 84968218
	s_delay_alu instid0(SALU_CYCLE_1)                          // 0000000B44D8: BF870009
	s_add_u32 s22, s4, s22                                     // 0000000B44DC: 80161604
	s_addc_u32 s23, s5, s23                                    // 0000000B44E0: 82171705
	s_clause 0x5                                               // 0000000B44E4: BF850005
	global_load_b128 v[53:56], v15, s[22:23]                   // 0000000B44E8: DC5E0000 3516000F
	global_load_b128 v[57:60], v15, s[22:23] offset:512        // 0000000B44F0: DC5E0200 3916000F
	global_load_b32 v64, v16, s[16:17] offset:1024             // 0000000B44F8: DC520400 40100010
	global_load_b32 v65, v16, s[18:19] offset:1024             // 0000000B4500: DC520400 41120010
	global_load_b32 v66, v16, s[20:21] offset:1024             // 0000000B4508: DC520400 42140010
	global_load_b32 v67, v16, s[22:23] offset:1024             // 0000000B4510: DC520400 43160010
	s_add_i32 s8, s8, -1                                       // 0000000B4518: 8108C108
	s_addk_i32 s12, 0x120                                      // 0000000B451C: B78C0120
	s_cmp_eq_u32 s8, 0                                         // 0000000B4520: BF068008
	s_waitcnt vmcnt(15)                                        // 0000000B4524: BF893FF7
	v_lshrrev_b32_e32 v68, 16, v62                             // 0000000B4528: 32887C90
	s_waitcnt vmcnt(14)                                        // 0000000B452C: BF893BF7
	v_bfe_u32 v63, v63, v12, 4                                 // 0000000B4530: D610003F 0212193F
	s_delay_alu instid0(VALU_DEP_2)                            // 0000000B4538: BF870002
	v_lshrrev_b32_e32 v68, v13, v68                            // 0000000B453C: 3288890D
	s_waitcnt vmcnt(13)                                        // 0000000B4540: BF8937F7
	v_ashrrev_i32_e32 v69, 4, v33                              // 0000000B4544: 348A4284
	v_and_b32_e32 v70, 0x7070707, v33                          // 0000000B4548: 368C42FF 07070707
	v_lshrrev_b32_e32 v33, 1, v33                              // 0000000B4550: 32424281
	v_ashrrev_i32_e32 v71, 4, v34                              // 0000000B4554: 348E4484
	v_lshlrev_b32_e32 v68, 4, v68                              // 0000000B4558: 30888884
	v_and_b32_e32 v78, 0x7070707, v69                          // 0000000B455C: 369C8AFF 07070707
	v_perm_b32 v77, s9, 0xbfad9881, v70                        // 0000000B4564: D644004D 0519FE09 BFAD9881
	v_perm_b32 v70, s11, 0x26190d01, v70                       // 0000000B4570: D6440046 0519FE0B 26190D01
	v_and_or_b32 v33, v33, s14, 0x3020100                      // 0000000B457C: D6570021 03FC1D21 03020100
	v_lshrrev_b32_e32 v69, 1, v69                              // 0000000B4588: 328A8A81
	v_and_b32_e32 v72, 0x7070707, v34                          // 0000000B458C: 369044FF 07070707
	v_lshrrev_b32_e32 v34, 1, v34                              // 0000000B4594: 32444481
	v_and_or_b32 v63, v68, 48, v63                             // 0000000B4598: D657003F 04FD6144
	v_perm_b32 v68, s9, 0xbfad9881, v78                        // 0000000B45A0: D6440044 0539FE09 BFAD9881
	v_perm_b32 v78, s11, 0x26190d01, v78                       // 0000000B45AC: D644004E 0539FE0B 26190D01
	v_perm_b32 v33, v70, v77, v33                              // 0000000B45B8: D6440021 04869B46
	v_and_or_b32 v69, v69, s14, 0x3020100                      // 0000000B45C0: D6570045 03FC1D45 03020100
	v_perm_b32 v79, s9, 0xbfad9881, v72                        // 0000000B45CC: D644004F 0521FE09 BFAD9881
	v_and_b32_e32 v80, 0x7070707, v71                          // 0000000B45D8: 36A08EFF 07070707
	v_perm_b32 v72, s11, 0x26190d01, v72                       // 0000000B45E0: D6440048 0521FE0B 26190D01
	v_and_or_b32 v34, v34, s14, 0x3020100                      // 0000000B45EC: D6570022 03FC1D22 03020100
	v_lshrrev_b32_e32 v71, 1, v71                              // 0000000B45F8: 328E8E81
	v_perm_b32 v68, v78, v68, v69                              // 0000000B45FC: D6440044 0516894E
	v_dot4_i32_i8 v17, v33, v17, 0                             // 0000000B4604: CC164011 7A022321
	s_waitcnt vmcnt(11)                                        // 0000000B460C: BF892FF7
	v_dot4_i32_i8 v25, v33, v25, 0                             // 0000000B4610: CC164019 7A023321
	s_waitcnt vmcnt(9)                                         // 0000000B4618: BF8927F7
	v_dot4_i32_i8 v37, v33, v37, 0                             // 0000000B461C: CC164025 7A024B21
	s_waitcnt vmcnt(7)                                         // 0000000B4624: BF891FF7
	v_dot4_i32_i8 v45, v33, v45, 0                             // 0000000B4628: CC16402D 7A025B21
	s_waitcnt vmcnt(5)                                         // 0000000B4630: BF8917F7
	v_dot4_i32_i8 v33, v33, v53, 0                             // 0000000B4634: CC164021 7A026B21
	v_ashrrev_i32_e32 v73, 4, v35                              // 0000000B463C: 34924684
	v_and_b32_e32 v74, 0x7070707, v35                          // 0000000B4640: 369446FF 07070707
	v_lshrrev_b32_e32 v35, 1, v35                              // 0000000B4648: 32464681
	v_perm_b32 v70, s9, 0xbfad9881, v80                        // 0000000B464C: D6440046 0541FE09 BFAD9881
	v_perm_b32 v77, s11, 0x26190d01, v80                       // 0000000B4658: D644004D 0541FE0B 26190D01
	v_perm_b32 v34, v72, v79, v34                              // 0000000B4664: D6440022 048A9F48
	v_and_or_b32 v71, v71, s14, 0x3020100                      // 0000000B466C: D6570047 03FC1D47 03020100
	v_dot4_i32_i8 v17, v68, v21, v17                           // 0000000B4678: CC164011 7C462B44
	v_dot4_i32_i8 v21, v68, v29, v25                           // 0000000B4680: CC164015 7C663B44
	v_dot4_i32_i8 v25, v68, v41, v37                           // 0000000B4688: CC164019 7C965344
	v_dot4_i32_i8 v29, v68, v49, v45                           // 0000000B4690: CC16401D 7CB66344
	s_waitcnt vmcnt(4)                                         // 0000000B4698: BF8913F7
	v_dot4_i32_i8 v33, v68, v57, v33                           // 0000000B469C: CC164021 7C867344
	v_perm_b32 v81, s9, 0xbfad9881, v74                        // 0000000B46A4: D6440051 0529FE09 BFAD9881
	v_and_b32_e32 v82, 0x7070707, v73                          // 0000000B46B0: 36A492FF 07070707
	v_perm_b32 v74, s11, 0x26190d01, v74                       // 0000000B46B8: D644004A 0529FE0B 26190D01
	v_and_or_b32 v35, v35, s14, 0x3020100                      // 0000000B46C4: D6570023 03FC1D23 03020100
	v_lshrrev_b32_e32 v73, 1, v73                              // 0000000B46D0: 32929281
	v_perm_b32 v69, v77, v70, v71                              // 0000000B46D4: D6440045 051E8D4D
	v_dot4_i32_i8 v17, v34, v18, v17                           // 0000000B46DC: CC164011 7C462522
	v_dot4_i32_i8 v18, v34, v26, v21                           // 0000000B46E4: CC164012 7C563522
	v_dot4_i32_i8 v21, v34, v38, v25                           // 0000000B46EC: CC164015 7C664D22
	v_dot4_i32_i8 v25, v34, v46, v29                           // 0000000B46F4: CC164019 7C765D22
	v_dot4_i32_i8 v26, v34, v54, v33                           // 0000000B46FC: CC16401A 7C866D22
	v_ashrrev_i32_e32 v75, 4, v36                              // 0000000B4704: 34964884
	v_and_b32_e32 v76, 0x7070707, v36                          // 0000000B4708: 369848FF 07070707
	v_lshrrev_b32_e32 v36, 1, v36                              // 0000000B4710: 32484881
	v_perm_b32 v72, s9, 0xbfad9881, v82                        // 0000000B4714: D6440048 0549FE09 BFAD9881
	v_perm_b32 v79, s11, 0x26190d01, v82                       // 0000000B4720: D644004F 0549FE0B 26190D01
	v_perm_b32 v35, v74, v81, v35                              // 0000000B472C: D6440023 048EA34A
	v_and_or_b32 v73, v73, s14, 0x3020100                      // 0000000B4734: D6570049 03FC1D49 03020100
	v_dot4_i32_i8 v17, v69, v22, v17                           // 0000000B4740: CC164011 7C462D45
	v_dot4_i32_i8 v18, v69, v30, v18                           // 0000000B4748: CC164012 7C4A3D45
	v_dot4_i32_i8 v21, v69, v42, v21                           // 0000000B4750: CC164015 7C565545
	v_dot4_i32_i8 v22, v69, v50, v25                           // 0000000B4758: CC164016 7C666545
	v_dot4_i32_i8 v25, v69, v58, v26                           // 0000000B4760: CC164019 7C6A7545
	v_perm_b32 v83, s9, 0xbfad9881, v76                        // 0000000B4768: D6440053 0531FE09 BFAD9881
	v_and_b32_e32 v84, 0x7070707, v75                          // 0000000B4774: 36A896FF 07070707
	v_perm_b32 v76, s11, 0x26190d01, v76                       // 0000000B477C: D644004C 0531FE0B 26190D01
	v_and_or_b32 v36, v36, s14, 0x3020100                      // 0000000B4788: D6570024 03FC1D24 03020100
	v_lshrrev_b32_e32 v75, 1, v75                              // 0000000B4794: 32969681
	v_perm_b32 v70, v79, v72, v73                              // 0000000B4798: D6440046 0526914F
	v_dot4_i32_i8 v17, v35, v19, v17                           // 0000000B47A0: CC164011 7C462723
	v_dot4_i32_i8 v18, v35, v27, v18                           // 0000000B47A8: CC164012 7C4A3723
	v_dot4_i32_i8 v19, v35, v39, v21                           // 0000000B47B0: CC164013 7C564F23
	v_dot4_i32_i8 v21, v35, v47, v22                           // 0000000B47B8: CC164015 7C5A5F23
	v_dot4_i32_i8 v22, v35, v55, v25                           // 0000000B47C0: CC164016 7C666F23
	v_perm_b32 v74, s9, 0xbfad9881, v84                        // 0000000B47C8: D644004A 0551FE09 BFAD9881
	v_perm_b32 v80, s11, 0x26190d01, v84                       // 0000000B47D4: D6440050 0551FE0B 26190D01
	v_perm_b32 v36, v76, v83, v36                              // 0000000B47E0: D6440024 0492A74C
	v_and_or_b32 v75, v75, s14, 0x3020100                      // 0000000B47E8: D657004B 03FC1D4B 03020100
	v_dot4_i32_i8 v17, v70, v23, v17                           // 0000000B47F4: CC164011 7C462F46
	v_dot4_i32_i8 v18, v70, v31, v18                           // 0000000B47FC: CC164012 7C4A3F46
	v_dot4_i32_i8 v19, v70, v43, v19                           // 0000000B4804: CC164013 7C4E5746
	v_dot4_i32_i8 v21, v70, v51, v21                           // 0000000B480C: CC164015 7C566746
	v_dot4_i32_i8 v22, v70, v59, v22                           // 0000000B4814: CC164016 7C5A7746
	v_perm_b32 v71, v80, v74, v75                              // 0000000B481C: D6440047 052E9550
	v_dot4_i32_i8 v17, v36, v20, v17                           // 0000000B4824: CC164011 7C462924
	v_dot4_i32_i8 v18, v36, v28, v18                           // 0000000B482C: CC164012 7C4A3924
	v_dot4_i32_i8 v19, v36, v40, v19                           // 0000000B4834: CC164013 7C4E5124
	v_dot4_i32_i8 v20, v36, v48, v21                           // 0000000B483C: CC164014 7C566124
	v_dot4_i32_i8 v21, v36, v56, v22                           // 0000000B4844: CC164015 7C5A7124
	v_subrev_nc_u32_e32 v63, 32, v63                           // 0000000B484C: 4E7E7EA0
	v_dot4_i32_i8 v17, v71, v24, v17                           // 0000000B4850: CC164011 7C463147
	v_dot4_i32_i8 v18, v71, v32, v18                           // 0000000B4858: CC164012 7C4A4147
	v_dot4_i32_i8 v19, v71, v44, v19                           // 0000000B4860: CC164013 7C4E5947
	v_dot4_i32_i8 v20, v71, v52, v20                           // 0000000B4868: CC164014 7C526947
	v_dot4_i32_i8 v21, v71, v60, v21                           // 0000000B4870: CC164015 7C567947
	v_mul_lo_u32 v17, v17, v63                                 // 0000000B4878: D72C0011 02027F11
	v_mul_lo_u32 v18, v18, v63                                 // 0000000B4880: D72C0012 02027F12
	v_mul_lo_u32 v19, v19, v63                                 // 0000000B4888: D72C0013 02027F13
	v_mul_lo_u32 v20, v20, v63                                 // 0000000B4890: D72C0014 02027F14
	v_mul_lo_u32 v21, v21, v63                                 // 0000000B4898: D72C0015 02027F15
	v_fma_mix_f32 v61, v62, v61, neg(0) op_sel_hi:[1,0,0]      // 0000000B48A0: CC20003D 8A027B3E
	s_waitcnt vmcnt(3)                                         // 0000000B48A8: BF890FF7
	v_fma_mix_f32 v64, v62, v64, neg(0) op_sel_hi:[1,0,0]      // 0000000B48AC: CC200040 8A02813E
	s_waitcnt vmcnt(2)                                         // 0000000B48B4: BF890BF7
	v_fma_mix_f32 v22, v62, v65, neg(0) op_sel_hi:[1,0,0]      // 0000000B48B8: CC200016 8A02833E
	s_waitcnt vmcnt(1)                                         // 0000000B48C0: BF8907F7
	v_fma_mix_f32 v23, v62, v66, neg(0) op_sel_hi:[1,0,0]      // 0000000B48C4: CC200017 8A02853E
	s_waitcnt vmcnt(0)                                         // 0000000B48CC: BF8903F7
	v_fma_mix_f32 v24, v62, v67, neg(0) op_sel_hi:[1,0,0]      // 0000000B48D0: CC200018 8A02873E
	v_cvt_f32_i32_e32 v17, v17                                 // 0000000B48D8: 7E220B11
	v_cvt_f32_i32_e32 v18, v18                                 // 0000000B48DC: 7E240B12
	v_cvt_f32_i32_e32 v19, v19                                 // 0000000B48E0: 7E260B13
	v_cvt_f32_i32_e32 v20, v20                                 // 0000000B48E4: 7E280B14
	v_cvt_f32_i32_e32 v21, v21                                 // 0000000B48E8: 7E2A0B15
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 0000000B48EC: BF870224
	v_dual_fmac_f32 v9, v64, v18 :: v_dual_add_nc_u32 v4, 4, v4// 0000000B48F0: C8202540 09040884
	v_fmac_f32_e32 v10, v61, v17                               // 0000000B48F8: 5614233D
	v_dual_fmac_f32 v8, v22, v19 :: v_dual_fmac_f32 v7, v23, v20// 0000000B48FC: C8002716 08062917
	s_delay_alu instid0(VALU_DEP_4)                            // 0000000B4904: BF870004
	v_fmac_f32_e32 v5, v24, v21                                // 0000000B4908: 560A2B18
	s_cbranch_scc0 65204                                       // 0000000B490C: BFA1FEB4 <_ZN8rdna_ffn16fused_iq4_swigluILi5ELi8ELb1EEEvPK12block_iq4_xsS3_PKjPfiii+0xe0>
	s_branch 5                                                 // 0000000B4910: BFA00005 <_ZN8rdna_ffn16fused_iq4_swigluILi5ELi8ELb1EEEvPK12block_iq4_xsS3_PKjPfiii+0x628>
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v8, 0               // 0000000B4914: CA100080 05080080
	v_dual_mov_b32 v7, 0 :: v_dual_mov_b32 v10, 0              // 0000000B491C: CA100080 070A0080
	v_mov_b32_e32 v9, 0                                        // 0000000B4924: 7E120280
	v_mbcnt_lo_u32_b32 v2, -1, 0                               // 0000000B4928: D71F0002 020100C1
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000B4930: BF870001
	v_bfi_b32 v3, v2, 0, 32                                    // 0000000B4934: D6120003 02810102
	v_xor_b32_e32 v4, 16, v2                                   // 0000000B493C: 3A080490
	v_xor_b32_e32 v12, 8, v2                                   // 0000000B4940: 3A180488
	v_xor_b32_e32 v13, 4, v2                                   // 0000000B4944: 3A1A0484
	v_xor_b32_e32 v14, 2, v2                                   // 0000000B4948: 3A1C0482
	v_xor_b32_e32 v15, 1, v2                                   // 0000000B494C: 3A1E0481
	v_cmp_lt_u32_e32 vcc_lo, v4, v3                            // 0000000B4950: 7C920704
	v_cndmask_b32_e32 v4, v2, v4, vcc_lo                       // 0000000B4954: 02080902
	v_cmp_lt_u32_e32 vcc_lo, v12, v3                           // 0000000B4958: 7C92070C
	v_cndmask_b32_e32 v12, v2, v12, vcc_lo                     // 0000000B495C: 02181902
	v_cmp_lt_u32_e32 vcc_lo, v13, v3                           // 0000000B4960: 7C92070D
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 0000000B4964: BF870122
	v_dual_cndmask_b32 v13, v2, v13 :: v_dual_lshlrev_b32 v12, 2, v12// 0000000B4968: CA621B02 0D0C1882
	v_cmp_lt_u32_e32 vcc_lo, v14, v3                           // 0000000B4970: 7C92070E
	v_lshlrev_b32_e32 v13, 2, v13                              // 0000000B4974: 301A1A82
	v_dual_cndmask_b32 v14, v2, v14 :: v_dual_lshlrev_b32 v11, 2, v4// 0000000B4978: CA621D02 0E0A0882
	v_cmp_lt_u32_e32 vcc_lo, v15, v3                           // 0000000B4980: 7C92070F
	ds_bpermute_b32 v4, v11, v10                               // 0000000B4984: DACC0000 04000A0B
	v_lshlrev_b32_e32 v14, 2, v14                              // 0000000B498C: 301C1C82
	v_cndmask_b32_e32 v2, v2, v15, vcc_lo                      // 0000000B4990: 02041F02
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000B4994: BF870001
	v_lshlrev_b32_e32 v15, 2, v2                               // 0000000B4998: 301E0482
	v_mul_u32_u24_e32 v2, 20, v6                               // 0000000B499C: 16040C94
	s_waitcnt lgkmcnt(0)                                       // 0000000B49A0: BF89FC07
	v_add_f32_e32 v4, v10, v4                                  // 0000000B49A4: 0608090A
	ds_bpermute_b32 v10, v12, v4                               // 0000000B49A8: DACC0000 0A00040C
	s_waitcnt lgkmcnt(0)                                       // 0000000B49B0: BF89FC07
	v_add_f32_e32 v4, v4, v10                                  // 0000000B49B4: 06081504
	ds_bpermute_b32 v10, v13, v4                               // 0000000B49B8: DACC0000 0A00040D
	s_waitcnt lgkmcnt(0)                                       // 0000000B49C0: BF89FC07
	v_add_f32_e32 v4, v4, v10                                  // 0000000B49C4: 06081504
	ds_bpermute_b32 v10, v14, v4                               // 0000000B49C8: DACC0000 0A00040E
	s_waitcnt lgkmcnt(0)                                       // 0000000B49D0: BF89FC07
	v_dual_add_f32 v3, v4, v10 :: v_dual_and_b32 v10, 63, v0   // 0000000B49D4: C9241504 030A00BF
	ds_bpermute_b32 v4, v15, v3                                // 0000000B49DC: DACC0000 0400030F
	v_cmp_eq_u32_e32 vcc_lo, 0, v10                            // 0000000B49E4: 7C941480
	s_waitcnt lgkmcnt(0)                                       // 0000000B49E8: BF89FC07
	v_add_f32_e32 v0, v3, v4                                   // 0000000B49EC: 06000903
	s_and_saveexec_b32 s0, vcc_lo                              // 0000000B49F0: BE80206A
	ds_store_b32 v2, v0                                        // 0000000B49F4: D8340000 00000002
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000B49FC: 8C7E007E
	ds_bpermute_b32 v3, v11, v9                                // 0000000B4A00: DACC0000 0300090B
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A08: BF89FC07
	v_add_f32_e32 v3, v9, v3                                   // 0000000B4A0C: 06060709
	ds_bpermute_b32 v4, v12, v3                                // 0000000B4A10: DACC0000 0400030C
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A18: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 0000000B4A1C: 06060903
	ds_bpermute_b32 v4, v13, v3                                // 0000000B4A20: DACC0000 0400030D
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A28: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 0000000B4A2C: 06060903
	ds_bpermute_b32 v4, v14, v3                                // 0000000B4A30: DACC0000 0400030E
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A38: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 0000000B4A3C: 06060903
	ds_bpermute_b32 v4, v15, v3                                // 0000000B4A40: DACC0000 0400030F
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A48: BF89FC07
	v_add_f32_e32 v3, v3, v4                                   // 0000000B4A4C: 06060903
	s_and_saveexec_b32 s0, vcc_lo                              // 0000000B4A50: BE80206A
	ds_store_b32 v2, v3 offset:4                               // 0000000B4A54: D8340004 00000302
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000B4A5C: 8C7E007E
	ds_bpermute_b32 v4, v11, v8                                // 0000000B4A60: DACC0000 0400080B
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A68: BF89FC07
	v_add_f32_e32 v4, v8, v4                                   // 0000000B4A6C: 06080908
	ds_bpermute_b32 v6, v12, v4                                // 0000000B4A70: DACC0000 0600040C
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A78: BF89FC07
	v_add_f32_e32 v4, v4, v6                                   // 0000000B4A7C: 06080D04
	ds_bpermute_b32 v6, v13, v4                                // 0000000B4A80: DACC0000 0600040D
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A88: BF89FC07
	v_add_f32_e32 v4, v4, v6                                   // 0000000B4A8C: 06080D04
	ds_bpermute_b32 v6, v14, v4                                // 0000000B4A90: DACC0000 0600040E
	s_waitcnt lgkmcnt(0)                                       // 0000000B4A98: BF89FC07
	v_add_f32_e32 v4, v4, v6                                   // 0000000B4A9C: 06080D04
	ds_bpermute_b32 v6, v15, v4                                // 0000000B4AA0: DACC0000 0600040F
	s_waitcnt lgkmcnt(0)                                       // 0000000B4AA8: BF89FC07
	v_add_f32_e32 v4, v4, v6                                   // 0000000B4AAC: 06080D04
	s_and_saveexec_b32 s0, vcc_lo                              // 0000000B4AB0: BE80206A
	ds_store_b32 v2, v4 offset:8                               // 0000000B4AB4: D8340008 00000402
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000B4ABC: 8C7E007E
	ds_bpermute_b32 v6, v11, v7                                // 0000000B4AC0: DACC0000 0600070B
	s_waitcnt lgkmcnt(0)                                       // 0000000B4AC8: BF89FC07
	v_add_f32_e32 v6, v7, v6                                   // 0000000B4ACC: 060C0D07
	ds_bpermute_b32 v7, v12, v6                                // 0000000B4AD0: DACC0000 0700060C
	s_waitcnt lgkmcnt(0)                                       // 0000000B4AD8: BF89FC07
	v_add_f32_e32 v6, v6, v7                                   // 0000000B4ADC: 060C0F06
	ds_bpermute_b32 v7, v13, v6                                // 0000000B4AE0: DACC0000 0700060D
	s_waitcnt lgkmcnt(0)                                       // 0000000B4AE8: BF89FC07
	v_add_f32_e32 v6, v6, v7                                   // 0000000B4AEC: 060C0F06
	ds_bpermute_b32 v7, v14, v6                                // 0000000B4AF0: DACC0000 0700060E
	s_waitcnt lgkmcnt(0)                                       // 0000000B4AF8: BF89FC07
	v_add_f32_e32 v6, v6, v7                                   // 0000000B4AFC: 060C0F06
	ds_bpermute_b32 v7, v15, v6                                // 0000000B4B00: DACC0000 0700060F
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B08: BF89FC07
	v_add_f32_e32 v6, v6, v7                                   // 0000000B4B0C: 060C0F06
	s_and_saveexec_b32 s0, vcc_lo                              // 0000000B4B10: BE80206A
	ds_store_b32 v2, v6 offset:12                              // 0000000B4B14: D834000C 00000602
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000B4B1C: 8C7E007E
	ds_bpermute_b32 v7, v11, v5                                // 0000000B4B20: DACC0000 0700050B
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B28: BF89FC07
	v_add_f32_e32 v5, v5, v7                                   // 0000000B4B2C: 060A0F05
	ds_bpermute_b32 v7, v12, v5                                // 0000000B4B30: DACC0000 0700050C
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B38: BF89FC07
	v_add_f32_e32 v5, v5, v7                                   // 0000000B4B3C: 060A0F05
	ds_bpermute_b32 v7, v13, v5                                // 0000000B4B40: DACC0000 0700050D
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B48: BF89FC07
	v_add_f32_e32 v5, v5, v7                                   // 0000000B4B4C: 060A0F05
	ds_bpermute_b32 v7, v14, v5                                // 0000000B4B50: DACC0000 0700050E
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B58: BF89FC07
	v_add_f32_e32 v5, v5, v7                                   // 0000000B4B5C: 060A0F05
	ds_bpermute_b32 v7, v15, v5                                // 0000000B4B60: DACC0000 0700050F
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B68: BF89FC07
	v_add_f32_e32 v5, v5, v7                                   // 0000000B4B6C: 060A0F05
	s_and_saveexec_b32 s0, vcc_lo                              // 0000000B4B70: BE80206A
	ds_store_b32 v2, v5 offset:16                              // 0000000B4B74: D8340010 00000502
	s_or_b32 exec_lo, exec_lo, s0                              // 0000000B4B7C: 8C7E007E
	s_waitcnt lgkmcnt(0)                                       // 0000000B4B80: BF89FC07
	s_barrier                                                  // 0000000B4B84: BFBD0000
	buffer_gl0_inv                                             // 0000000B4B88: E0AC0000 00000000
	s_mov_b32 s0, exec_lo                                      // 0000000B4B90: BE80007E
	v_cmpx_eq_u32_e32 32, v10                                  // 0000000B4B94: 7D9414A0
	s_cbranch_execz 290                                        // 0000000B4B98: BFA50122 <_ZN8rdna_ffn16fused_iq4_swigluILi5ELi8ELb1EEEvPK12block_iq4_xsS3_PKjPfiii+0xd24>
	ds_load_2addr_b32 v[7:8], v2 offset1:1                     // 0000000B4B9C: D8DC0100 07000002
	ds_load_2addr_b32 v[9:10], v2 offset0:2 offset1:3          // 0000000B4BA4: D8DC0302 09000002
	ds_load_b32 v11, v2 offset:16                              // 0000000B4BAC: D8D80010 0B000002
	v_ashrrev_i32_e32 v2, 31, v1                               // 0000000B4BB4: 3404029F
	s_ashr_i32 s11, s10, 31                                    // 0000000B4BB8: 860B9F0A
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000B4BBC: BF870001
	v_lshlrev_b64 v[1:2], 2, v[1:2]                            // 0000000B4BC0: D73C0001 02020282
	s_waitcnt lgkmcnt(2)                                       // 0000000B4BC8: BF89FC27
	v_dual_mul_f32 v12, 0xbfb8aa3b, v7 :: v_dual_mul_f32 v13, 0xbfb8aa3b, v8// 0000000B4BCC: C8C60EFF 0C0C10FF BFB8AA3B
	s_waitcnt lgkmcnt(1)                                       // 0000000B4BD8: BF89FC17
	v_dual_mul_f32 v14, 0xbfb8aa3b, v9 :: v_dual_mul_f32 v15, 0xbfb8aa3b, v10// 0000000B4BDC: C8C612FF 0E0E14FF BFB8AA3B
	v_cmp_nlt_f32_e32 vcc_lo, 0x42ce8ed0, v7                   // 0000000B4BE8: 7C3C0EFF 42CE8ED0
	s_delay_alu instid0(VALU_DEP_3)                            // 0000000B4BF0: BF870003
	v_fma_f32 v18, 0xbfb8aa3b, v7, -v12                        // 0000000B4BF4: D6130012 84320EFF BFB8AA3B
	v_fma_f32 v20, 0xbfb8aa3b, v8, -v13                        // 0000000B4C00: D6130014 843610FF BFB8AA3B
	v_rndne_f32_e32 v17, v12                                   // 0000000B4C0C: 7E22470C
	v_rndne_f32_e32 v23, v15                                   // 0000000B4C10: 7E2E470F
	v_fma_f32 v24, 0xbfb8aa3b, v10, -v15                       // 0000000B4C14: D6130018 843E14FF BFB8AA3B
	v_rndne_f32_e32 v19, v13                                   // 0000000B4C20: 7E26470D
	v_fmac_f32_e32 v20, 0xb2a5705f, v8                         // 0000000B4C24: 562810FF B2A5705F
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000000B4C2C: BF870214
	v_dual_sub_f32 v12, v12, v17 :: v_dual_sub_f32 v15, v15, v23// 0000000B4C30: C94A230C 0C0E2F0F
	v_fmac_f32_e32 v24, 0xb2a5705f, v10                        // 0000000B4C38: 563014FF B2A5705F
	v_fmac_f32_e32 v18, 0xb2a5705f, v7                         // 0000000B4C40: 56240EFF B2A5705F
	v_sub_f32_e32 v13, v13, v19                                // 0000000B4C48: 081A270D
	s_waitcnt lgkmcnt(0)                                       // 0000000B4C4C: BF89FC07
	v_mul_f32_e32 v16, 0xbfb8aa3b, v11                         // 0000000B4C50: 102016FF BFB8AA3B
	v_rndne_f32_e32 v21, v14                                   // 0000000B4C58: 7E2A470E
	v_add_f32_e32 v15, v15, v24                                // 0000000B4C5C: 061E310F
	v_fma_f32 v22, 0xbfb8aa3b, v9, -v14                        // 0000000B4C60: D6130016 843A12FF BFB8AA3B
	v_dual_add_f32 v12, v12, v18 :: v_dual_add_f32 v13, v13, v20// 0000000B4C6C: C908250C 0C0C290D
	v_cvt_i32_f32_e32 v20, v23                                 // 0000000B4C74: 7E281117
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4C78: BF870194
	v_exp_f32_e32 v15, v15                                     // 0000000B4C7C: 7E1E4B0F
	v_fmac_f32_e32 v22, 0xb2a5705f, v9                         // 0000000B4C80: 562C12FF B2A5705F
	s_delay_alu instid0(VALU_DEP_3)                            // 0000000B4C88: BF870003
	v_exp_f32_e32 v12, v12                                     // 0000000B4C8C: 7E184B0C
	v_exp_f32_e32 v13, v13                                     // 0000000B4C90: 7E1A4B0D
	v_cvt_i32_f32_e32 v17, v17                                 // 0000000B4C94: 7E221111
	v_cvt_i32_f32_e32 v18, v19                                 // 0000000B4C98: 7E241113
	v_cvt_i32_f32_e32 v19, v21                                 // 0000000B4C9C: 7E261115
	v_rndne_f32_e32 v25, v16                                   // 0000000B4CA0: 7E324710
	v_fma_f32 v26, 0xbfb8aa3b, v11, -v16                       // 0000000B4CA4: D613001A 844216FF BFB8AA3B
	s_delay_alu instid0(TRANS32_DEP_3) | instskip(SKIP_1) | instid1(TRANS32_DEP_2)// 0000000B4CB0: BF870327
	v_ldexp_f32 v15, v15, v20                                  // 0000000B4CB4: D71C000F 0202290F
	v_sub_f32_e32 v14, v14, v21                                // 0000000B4CBC: 081C2B0E
	v_ldexp_f32 v12, v12, v17                                  // 0000000B4CC0: D71C000C 0202230C
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 0000000B4CC8: BF870225
	v_ldexp_f32 v13, v13, v18                                  // 0000000B4CCC: D71C000D 0202250D
	v_cvt_i32_f32_e32 v21, v25                                 // 0000000B4CD4: 7E2A1119
	v_add_f32_e32 v14, v14, v22                                // 0000000B4CD8: 061C2D0E
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 0000000B4CDC: BF8701A4
	v_cndmask_b32_e32 v12, 0, v12, vcc_lo                      // 0000000B4CE0: 02181880
	v_cmp_nlt_f32_e32 vcc_lo, 0x42ce8ed0, v8                   // 0000000B4CE4: 7C3C10FF 42CE8ED0
	v_exp_f32_e32 v14, v14                                     // 0000000B4CEC: 7E1C4B0E
	v_cndmask_b32_e32 v13, 0, v13, vcc_lo                      // 0000000B4CF0: 021A1A80
	v_cmp_nlt_f32_e32 vcc_lo, 0x42ce8ed0, v9                   // 0000000B4CF4: 7C3C12FF 42CE8ED0
	s_waitcnt_depctr depctr_va_vdst(0)                         // 0000000B4CFC: BF880F9F
	v_ldexp_f32 v14, v14, v19                                  // 0000000B4D00: D71C000E 0202270E
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_2)// 0000000B4D08: BF870141
	v_cndmask_b32_e32 v14, 0, v14, vcc_lo                      // 0000000B4D0C: 021C1C80
	v_cmp_ngt_f32_e32 vcc_lo, 0xc2b17218, v7                   // 0000000B4D10: 7C360EFF C2B17218
	v_cndmask_b32_e32 v12, 0x7f800000, v12, vcc_lo             // 0000000B4D18: 021818FF 7F800000
	v_cmp_ngt_f32_e32 vcc_lo, 0xc2b17218, v8                   // 0000000B4D20: 7C3610FF C2B17218
	v_dual_add_f32 v12, 1.0, v12 :: v_dual_cndmask_b32 v13, 0x7f800000, v13// 0000000B4D28: C91218F2 0C0C1AFF 7F800000
	v_cmp_nlt_f32_e32 vcc_lo, 0x42ce8ed0, v10                  // 0000000B4D34: 7C3C14FF 42CE8ED0
	v_fmac_f32_e32 v26, 0xb2a5705f, v11                        // 0000000B4D3C: 563416FF B2A5705F
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000000B4D44: BF870213
	v_div_scale_f32 v17, null, v12, v12, v7                    // 0000000B4D48: D6FC7C11 041E190C
	v_add_f32_e32 v13, 1.0, v13                                // 0000000B4D50: 061A1AF2
	v_dual_cndmask_b32 v15, 0, v15 :: v_dual_sub_f32 v16, v16, v25// 0000000B4D54: CA4A1E80 0F103310
	v_cmp_ngt_f32_e32 vcc_lo, 0xc2b17218, v9                   // 0000000B4D5C: 7C3612FF C2B17218
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4D64: BF870194
	v_rcp_f32_e32 v20, v17                                     // 0000000B4D68: 7E285511
	v_div_scale_f32 v18, null, v13, v13, v8                    // 0000000B4D6C: D6FC7C12 04221B0D
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_3) | instid1(VALU_DEP_4)// 0000000B4D74: BF870243
	v_add_f32_e32 v16, v16, v26                                // 0000000B4D78: 06203510
	v_cndmask_b32_e32 v14, 0x7f800000, v14, vcc_lo             // 0000000B4D7C: 021C1CFF 7F800000
	v_cmp_nlt_f32_e32 vcc_lo, 0x42ce8ed0, v11                  // 0000000B4D84: 7C3C16FF 42CE8ED0
	v_div_scale_f32 v26, s0, v8, v13, v8                       // 0000000B4D8C: D6FC001A 04221B08
	v_exp_f32_e32 v16, v16                                     // 0000000B4D94: 7E204B10
	s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000B4D98: BF870096
	v_fma_f32 v23, -v17, v20, 1.0                              // 0000000B4D9C: D6130017 23CA2911
	v_fmac_f32_e32 v20, v23, v20                               // 0000000B4DA4: 56282917
	s_waitcnt_depctr depctr_va_vdst(0)                         // 0000000B4DA8: BF880F9F
	v_ldexp_f32 v16, v16, v21                                  // 0000000B4DAC: D71C0010 02022B10
	v_rcp_f32_e32 v21, v18                                     // 0000000B4DB4: 7E2A5512
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_1)// 0000000B4DB8: BF8700C1
	v_cndmask_b32_e32 v16, 0, v16, vcc_lo                      // 0000000B4DBC: 02202080
	v_cmp_ngt_f32_e32 vcc_lo, 0xc2b17218, v10                  // 0000000B4DC0: 7C3614FF C2B17218
	v_cndmask_b32_e32 v15, 0x7f800000, v15, vcc_lo             // 0000000B4DC8: 021E1EFF 7F800000
	v_add_co_u32 v1, vcc_lo, s6, v1                            // 0000000B4DD0: D7006A01 02020206
	v_add_co_ci_u32_e64 v2, null, s7, v2, vcc_lo               // 0000000B4DD8: D5207C02 01AA0407
	v_cmp_ngt_f32_e32 vcc_lo, 0xc2b17218, v11                  // 0000000B4DE0: 7C3616FF C2B17218
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_3)// 0000000B4DE8: BF8701B5
	v_fma_f32 v24, -v18, v21, 1.0                              // 0000000B4DEC: D6130018 23CA2B12
	v_dual_add_f32 v15, 1.0, v15 :: v_dual_cndmask_b32 v16, 0x7f800000, v16// 0000000B4DF4: C9121EF2 0F1020FF 7F800000
	v_div_scale_f32 v25, vcc_lo, v7, v12, v7                   // 0000000B4E00: D6FC6A19 041E1907
	v_fmac_f32_e32 v21, v24, v21                               // 0000000B4E08: 562A2B18
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000000B4E0C: BF870213
	v_div_scale_f32 v27, null, v15, v15, v10                   // 0000000B4E10: D6FC7C1B 042A1F0F
	v_add_f32_e32 v16, 1.0, v16                                // 0000000B4E18: 062020F2
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4E1C: BF870193
	v_dual_mul_f32 v28, v25, v20 :: v_dual_mul_f32 v29, v26, v21// 0000000B4E20: C8C62919 1C1C2B1A
	v_rcp_f32_e32 v24, v27                                     // 0000000B4E28: 7E30551B
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000B4E2C: BF870112
	v_div_scale_f32 v33, null, v16, v16, v11                   // 0000000B4E30: D6FC7C21 042E2110
	v_fma_f32 v31, -v17, v28, v25                              // 0000000B4E38: D613001F 24663911
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000B4E40: BF870093
	v_fma_f32 v32, -v18, v29, v26                              // 0000000B4E44: D6130020 246A3B12
	v_dual_fmac_f32 v28, v31, v20 :: v_dual_fmac_f32 v29, v32, v21// 0000000B4E4C: C800291F 1C1C2B20
	s_waitcnt_depctr depctr_va_vdst(0)                         // 0000000B4E54: BF880F9F
	v_fma_f32 v35, -v27, v24, 1.0                              // 0000000B4E58: D6130023 23CA311B
	v_rcp_f32_e32 v31, v33                                     // 0000000B4E60: 7E3E5521
	v_fma_f32 v17, -v17, v28, v25                              // 0000000B4E64: D6130011 24663911
	v_fma_f32 v18, -v18, v29, v26                              // 0000000B4E6C: D6130012 246A3B12
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(VALU_DEP_4)// 0000000B4E74: BF870223
	v_fmac_f32_e32 v24, v35, v24                               // 0000000B4E78: 56303123
	v_div_scale_f32 v26, s3, v11, v16, v11                     // 0000000B4E7C: D6FC031A 042E210B
	v_div_fmas_f32 v17, v17, v20, v28                          // 0000000B4E84: D6370011 04722911
	s_mov_b32 vcc_lo, s0                                       // 0000000B4E8C: BEEA0000
	v_div_fmas_f32 v18, v18, v21, v29                          // 0000000B4E90: D6370012 04762B12
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4E98: BF870195
	v_fma_f32 v20, -v33, v31, 1.0                              // 0000000B4E9C: D6130014 23CA3F21
	v_div_fixup_f32 v7, v17, v12, v7                           // 0000000B4EA4: D6270007 041E1911
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4EAC: BF870193
	v_div_fixup_f32 v8, v18, v13, v8                           // 0000000B4EB0: D6270008 04221B12
	v_dual_add_f32 v14, 1.0, v14 :: v_dual_fmac_f32 v31, v20, v31// 0000000B4EB8: C9001CF2 0E1E3F14
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000B4EC0: BF870112
	v_dual_mul_f32 v0, v0, v7 :: v_dual_mul_f32 v13, v3, v8    // 0000000B4EC4: C8C60F00 000C1103
	v_div_scale_f32 v19, null, v14, v14, v9                    // 0000000B4ECC: D6FC7C13 04261D0E
	v_div_scale_f32 v30, s1, v9, v14, v9                       // 0000000B4ED4: D6FC011E 04261D09
	s_mov_b32 vcc_lo, s1                                       // 0000000B4EDC: BEEA0001
	s_lshl_b64 s[0:1], s[10:11], 2                             // 0000000B4EE0: 8480820A
	v_rcp_f32_e32 v22, v19                                     // 0000000B4EE4: 7E2C5513
	s_waitcnt_depctr depctr_va_vdst(0)                         // 0000000B4EE8: BF880F9F
	v_fma_f32 v23, -v19, v22, 1.0                              // 0000000B4EEC: D6130017 23CA2D13
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000000B4EF4: BF8700A1
	v_fmac_f32_e32 v22, v23, v22                               // 0000000B4EF8: 562C2D17
	v_div_scale_f32 v23, s2, v10, v15, v10                     // 0000000B4EFC: D6FC0217 042A1F0A
	v_dual_mul_f32 v34, v30, v22 :: v_dual_mul_f32 v25, v23, v24// 0000000B4F04: C8C62D1E 22183117
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000B4F0C: BF870111
	v_fma_f32 v32, -v19, v34, v30                              // 0000000B4F10: D6130020 247A4513
	v_fma_f32 v12, -v27, v25, v23                              // 0000000B4F18: D613000C 245E331B
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000B4F20: BF870112
	v_fmac_f32_e32 v34, v32, v22                               // 0000000B4F24: 56442D20
	v_dual_fmac_f32 v25, v12, v24 :: v_dual_mul_f32 v12, v26, v31// 0000000B4F28: C806310C 190C3F1A
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000B4F30: BF870112
	v_fma_f32 v17, -v19, v34, v30                              // 0000000B4F34: D6130011 247A4513
	v_fma_f32 v3, -v27, v25, v23                               // 0000000B4F3C: D6130003 245E331B
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4F44: BF870193
	v_fma_f32 v8, -v33, v12, v26                               // 0000000B4F48: D6130008 246A1921
	v_div_fmas_f32 v7, v17, v22, v34                           // 0000000B4F50: D6370007 048A2D11
	s_mov_b32 vcc_lo, s2                                       // 0000000B4F58: BEEA0002
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 0000000B4F5C: BF8701A2
	v_fmac_f32_e32 v12, v8, v31                                // 0000000B4F60: 56183F08
	v_div_fmas_f32 v3, v3, v24, v25                            // 0000000B4F64: D6370003 04663103
	v_div_fixup_f32 v9, v7, v14, v9                            // 0000000B4F6C: D6270009 04261D07
	v_add_co_u32 v7, vcc_lo, v1, s0                            // 0000000B4F74: D7006A07 02000101
	s_delay_alu instid0(VALU_DEP_4)                            // 0000000B4F7C: BF870004
	v_fma_f32 v14, -v33, v12, v26                              // 0000000B4F80: D613000E 246A1921
	v_add_co_ci_u32_e64 v8, null, s1, v2, vcc_lo               // 0000000B4F88: D5207C08 01AA0401
	s_mov_b32 vcc_lo, s3                                       // 0000000B4F90: BEEA0003
	v_mul_f32_e32 v17, v4, v9                                  // 0000000B4F94: 10221304
	v_div_fixup_f32 v9, v3, v15, v10                           // 0000000B4F98: D6270009 042A1F03
	v_div_fmas_f32 v10, v14, v31, v12                          // 0000000B4FA0: D637000A 04323F0E
	v_add_co_u32 v3, vcc_lo, v7, s0                            // 0000000B4FA8: D7006A03 02000107
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000000B4FB0: BF870211
	v_add_co_ci_u32_e64 v4, null, s1, v8, vcc_lo               // 0000000B4FB4: D5207C04 01AA1001
	v_mul_f32_e32 v12, v6, v9                                  // 0000000B4FBC: 10181306
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000000B4FC0: BF870214
	v_div_fixup_f32 v6, v10, v16, v11                          // 0000000B4FC4: D6270006 042E210A
	v_add_co_u32 v9, vcc_lo, v3, s0                            // 0000000B4FCC: D7006A09 02000103
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000B4FD4: BF870191
	v_add_co_ci_u32_e64 v10, null, s1, v4, vcc_lo              // 0000000B4FD8: D5207C0A 01AA0801
	v_mul_f32_e32 v11, v5, v6                                  // 0000000B4FE0: 10160D05
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000B4FE4: BF870093
	v_add_co_u32 v5, vcc_lo, v9, s0                            // 0000000B4FE8: D7006A05 02000109
	v_add_co_ci_u32_e64 v6, null, s1, v10, vcc_lo              // 0000000B4FF0: D5207C06 01AA1401
	s_clause 0x4                                               // 0000000B4FF8: BF850004
	global_store_b32 v[1:2], v0, off                           // 0000000B4FFC: DC6A0000 007C0001
	global_store_b32 v[7:8], v13, off                          // 0000000B5004: DC6A0000 007C0D07
	global_store_b32 v[3:4], v17, off                          // 0000000B500C: DC6A0000 007C1103
	global_store_b32 v[9:10], v12, off                         // 0000000B5014: DC6A0000 007C0C09
	global_store_b32 v[5:6], v11, off                          // 0000000B501C: DC6A0000 007C0B05
	s_endpgm                                                   // 0000000B5024: BFB00000
		...
