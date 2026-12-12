//! WebAssembly interface (no wasm-bindgen): the host writes UTF-8 into memory from `alloc`,
//! passes (ptr, len), and reads results from the f64 buffer at `out_ptr`.
//!
//! out buffer after `calc`: [maxHP, lo, hi, kind, ...]
//!   kind 0: number          -> [.., value]
//!   kind 1: 16 rolls        -> [.., r0..r15]
//!   kind 2: matrix          -> [.., rows, row0[16], row1[16], ...]
//!   kind 3: [x, x]          -> [.., x]
//! lo/hi are Result.range(). Negative return codes mean an error (text at err_ptr/err_len).
use crate::mech::{damage_range, Damage};
use crate::Calc;
use std::cell::RefCell;

thread_local! {
    static CALC: RefCell<Calc> = RefCell::new(Calc::new());
    static ERR: RefCell<String> = const { RefCell::new(String::new()) };
}
static mut OUT: [f64; 4 + 16 * 16] = [0.0; 4 + 16 * 16];

fn set_err(e: String) -> i32 {
    ERR.with(|x| *x.borrow_mut() = e);
    -1
}

unsafe fn text<'a>(ptr: *const u8, len: usize) -> &'a str {
    std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len))
}

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr, 0, len.max(1)));
}

#[no_mangle]
pub extern "C" fn out_ptr() -> *const f64 {
    unsafe { std::ptr::addr_of!(OUT) as *const f64 }
}

#[no_mangle]
pub extern "C" fn err_ptr() -> *const u8 {
    ERR.with(|x| x.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn err_len() -> usize {
    ERR.with(|x| x.borrow().len())
}

#[no_mangle]
pub extern "C" fn init() {
    CALC.with(|_| ());
}

/// The @smogon/calc version the data was exported from, as text at err_ptr/err_len.
#[no_mangle]
pub extern "C" fn data_version() {
    CALC.with(|c| {
        let v = c.borrow().data.calc_version.clone();
        ERR.with(|x| *x.borrow_mut() = v);
    });
}

#[no_mangle]
pub extern "C" fn clear() {
    CALC.with(|c| c.borrow_mut().clear());
}

/// Registers a spec; returns its handle, or -1. Also writes [maxHP, spe] to out.
#[no_mangle]
pub unsafe extern "C" fn add_mon(ptr: *const u8, len: usize) -> i32 {
    let s = text(ptr, len);
    CALC.with(|c| {
        let mut c = c.borrow_mut();
        match c.add_mon_json(s) {
            Ok(h) => {
                let m = &c.mons[h as usize];
                OUT[0] = m.max_hp();
                OUT[1] = m.stats[5];
                h as i32
            }
            Err(e) => set_err(e),
        }
    })
}

/// Types of a registered spec, as "Type1,Type2" at err_ptr/err_len (reused as a text buffer).
#[no_mangle]
pub extern "C" fn mon_types(h: u32) -> i32 {
    CALC.with(|c| {
        let c = c.borrow();
        match c.mons.get(h as usize) {
            Some(m) => {
                let t: Vec<&str> = m.types.iter().copied().filter(|t| !t.is_empty()).collect();
                ERR.with(|x| *x.borrow_mut() = t.join(","));
                0
            }
            None => set_err("bad handle".into()),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn add_field(ptr: *const u8, len: usize) -> i32 {
    let s = text(ptr, len);
    CALC.with(|c| match c.borrow_mut().add_field_json(s) {
        Ok(h) => h as i32,
        Err(e) => set_err(e),
    })
}

#[no_mangle]
pub unsafe extern "C" fn add_move(ptr: *const u8, len: usize) -> i32 {
    let s = text(ptr, len);
    CALC.with(|c| c.borrow_mut().move_handle(s) as i32)
}

#[no_mangle]
pub unsafe extern "C" fn calc(att: u32, def: u32, mv: u32, field: u32) -> i32 {
    CALC.with(|c| match c.borrow().calc(att, def, mv, field) {
        Ok((dmg, max_hp)) => {
            let (lo, hi) = damage_range(&dmg);
            OUT[0] = max_hp;
            OUT[1] = lo;
            OUT[2] = hi;
            match &dmg {
                Damage::Num(x) => {
                    OUT[3] = 0.0;
                    OUT[4] = *x;
                }
                Damage::List(l) => {
                    OUT[3] = 1.0;
                    OUT[4..20].copy_from_slice(l);
                }
                Damage::Matrix(m) => {
                    OUT[3] = 2.0;
                    let rows = m.len().min(16);
                    OUT[4] = rows as f64;
                    for (i, r) in m.iter().take(rows).enumerate() {
                        OUT[5 + 16 * i..5 + 16 * (i + 1)].copy_from_slice(r);
                    }
                }
                Damage::Pair(x) => {
                    OUT[3] = 3.0;
                    OUT[4] = *x;
                }
            }
            0
        }
        Err(e) => set_err(e),
    })
}
