use libipld::{Cid, Ipld};

/// Gets another `Ipld` object of an indeterminate type from the given `Ipld` object,
/// following the given path. For example:
/// 
///     get(&ipld, &["subject", "cid"])
/// 
/// ...will get the object under the `subject.cid` key. Returns `None` if there is no
/// object under such key.
pub fn get<'a>(mut ipld: &'a Ipld, path: &[&str]) -> Option<&'a Ipld> {
    for part in path {
        if let Ipld::Map(map) = &ipld {
            ipld = map.get(*part)?;
        } else {
            return None;
        }
    }

    return Some(ipld);
}

/// Gets a `String` object from the given `Ipld` object, following the given path.
/// Usage is similar to the `get` function. Returns `None` if there is no
/// object under such key, or if the object does exist, but is of a different type.
pub fn get_string<'a>(ipld: &'a Ipld, path: &[&str]) -> Option<&'a String> {
    return match get(ipld, path) {
        Some(Ipld::String(str)) => Some(str),
        _ => None,
    };
}

/// Gets a `i64` object from the given `Ipld` object, following the given path.
/// Usage is similar to the `get` function. Returns `None` if there is no
/// object under such key, or if the object does exist, but is of a different type.
/// 
/// Note that if the integer exceeds the limit for a 64-bit signed integer, this
/// function will return `None`, even if the object exists.
pub fn get_int(ipld: &Ipld, path: &[&str]) -> Option<i64> {
    return match get(ipld, path) {
        Some(Ipld::Integer(i)) => if *i > i64::MAX.into() { None } else { Some(*i as i64) },
        _ => None,
    };
}

/// Gets a `Cid` link object from the given `Ipld` object, following the given path.
/// Usage is similar to the `get` function. Returns `None` if there is no
/// object under such key, or if the object does exist, but is of a different type.
pub fn get_cid_link<'a>(ipld: &'a Ipld, path: &[&str]) -> Option<&'a Cid> {
    return match get(ipld, path) {
        Some(Ipld::Link(cid)) => Some(cid),
        _ => None,
    };
}
