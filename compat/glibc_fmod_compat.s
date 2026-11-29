/* CUDA's static libraries reference `fmod`. On glibc >= 2.38 the linker picks
 * fmod@GLIBC_2.38, which does not exist on HiveOS (glibc 2.36). Define a
 * hidden local `fmod` that tail-calls the GLIBC_2.2.5 version instead.
 *
 * `.hidden` keeps this definition out of the dynamic symbol table so the
 * versioned alias resolves to libm rather than back to this wrapper. */
	.symver __compat_fmod, fmod@GLIBC_2.2.5
	.hidden fmod
	.globl fmod
	.type fmod, @function
fmod:
	jmp __compat_fmod
	.size fmod, .-fmod
	.section .note.GNU-stack,"",@progbits
