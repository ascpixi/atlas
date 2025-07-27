use std::collections::{HashMap, HashSet};

use libipld::{cbor::DagCborCodec, Cid, Ipld};
use libipld::prelude::Codec;

use crate::iter_two;

/// Gets another `Ipld` object of an indeterminate type from the given `Ipld` object,
/// following the given path. For example:
/// 
///     car_get(&ipld, &["subject", "cid"])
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

/// Checks if the given `Ipld` object contains an object under the given path (key).
pub fn has(mut ipld: &Ipld, path: &[&str]) -> bool {
    for part in path.iter().take(path.len() - 1) {
        match ipld {
            Ipld::Map(map) => match map.get(*part) {
                Some(subentry) => ipld = subentry,
                None => return false,
            },
            _ => return false,
        }
    }

    return matches!(ipld, Ipld::Map(map) if map.contains_key(*path.last().unwrap()));
}

/// Gets a `String` object from the given `Ipld` object, following the given path.
/// Usage is similar to the `car_get` function. Returns `None` if there is no
/// object under such key, or if the object does exist, but is of a different type.
pub fn get_string<'a>(ipld: &'a Ipld, path: &[&str]) -> Option<&'a String> {
    return match get(ipld, path) {
        Some(Ipld::String(str)) => Some(str),
        _ => None,
    };
}

/// Gets a `i64` object from the given `Ipld` object, following the given path.
/// Usage is similar to the `car_get` function. Returns `None` if there is no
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

/// Gets a `Vec<u8>` object from the given `Ipld` object, following the given path.
/// Usage is similar to the `car_get` function. Returns `None` if there is no
/// object under such key, or if the object does exist, but is of a different type.
pub fn get_bytes<'a>(ipld: &'a Ipld, path: &[&str]) -> Option<&'a Vec<u8>> {
    return match get(ipld, path) {
        Some(Ipld::Bytes(bytes)) => Some(bytes),
        _ => None,
    };
}

/// Gets a `Cid` link object from the given `Ipld` object, following the given path.
/// Usage is similar to the `car_get` function. Returns `None` if there is no
/// object under such key, or if the object does exist, but is of a different type.
pub fn get_cid_link<'a>(ipld: &'a Ipld, path: &[&str]) -> Option<&'a Cid> {
    return match get(ipld, path) {
        Some(Ipld::Link(cid)) => Some(cid),
        _ => None,
    };
}

/// Gets a block from a CAR given the CID key. Returns `None` if no block with the
/// given key is found.
pub fn get_block<'a>(blocks: &'a Vec<(Cid, Ipld)>, key: &Cid) -> Option<&'a Ipld> {
    for (cid, block) in blocks {
        if key == cid {
            return Some(block);
        }
    }

    return None;
}

// pub struct MstTreeEntry {
//     pub prefixlen: i32, // "p"
//     pub keysuffix: Vec<u8>, // "k"
//     pub value: Cid
// }

// pub struct MstLookup<'a> {
//     /// Encodes the 'e' fields of nodes, in arbitrary order. The values in the `lookup` map
//     /// index into this vector.
//     nodes: Vec<Vec<MstTreeEntry>>,

//     /// Maps CIDs to indices into `nodes`.
//     lookup: HashMap<&'a Cid, usize>
// }

// impl<'a> MstLookup<'a> {
//     /// Gets the `e` (entries) value that holds an `MstTreeEntry`, with a `v` (value) field
//     /// equal to `cid`.
//     pub fn entries_for(&'a self, cid: &Cid) -> Option<&'a Vec<MstTreeEntry>> {
//         let idx = self.lookup.get(cid)?;
//         return Some(&self.nodes[*idx]);
//     }

//     /// Builds an MST lookup from the given CAR blocks, starting from the block indexed by `root`.  
//     pub fn new(root: Cid, blocks: &HashMap<&Cid, &Vec<u8>>) -> Result<MstLookup<'a>, &'static str> {
//         let mut mst = MstLookup {
//             nodes: Vec::with_capacity(blocks.len()),
//             lookup: HashMap::with_capacity(blocks.len())
//         };
        
//         fn traverse<'a>(
//             target: &Cid,
//             blocks: &HashMap<&Cid, &Vec<u8>>,
//             mst: &mut MstLookup<'a>
//         ) -> Result<(), &'static str> {
//             let block = blocks.get(target);
//             if block.is_none() {
//                 return Err("no block found for the given node CID");
//             }

//             let block: Result<Ipld, libipld::error::Error> = DagCborCodec.decode(block.unwrap());
//             if block.is_err() {
//                 return Err("invalid MST block (DAG-CBOR might be malformed)");
//             }

//             let block = match block.unwrap() {
//                 Ipld::Map(x) => x,
//                 _ => return Err("invalid MST node type")
//             };

//             if block.len() != 2 || !block.contains_key("e") || !block.contains_key("l") {
//                 return Err("invalid MST node structure");
//             }

//             let raw_entries = match block.get("e").unwrap() {
//                 Ipld::List(x) => x,
//                 _ => return Err("MST node's 'e' field is not a list")
//             };

//             // Given the raw IPLD list of MstTreeEntry, we convert it to a more memory-efficient
//             // Rust representation. We can throw the IPLD away afterwards, we don't really care
//             let mut subtrees: Vec<Option<Cid>> = Vec::with_capacity(raw_entries.len());
//             let mut entries: Vec<MstTreeEntry> = Vec::with_capacity(raw_entries.len());
//             for raw_entry in raw_entries {
//                 let raw_entry = match raw_entry {
//                     Ipld::Map(x) => x,
//                     _ => return Err("invalid MST tree entry type (expected a map)")
//                 };

//                 entries.push(
//                     MstTreeEntry {
//                         prefixlen: match raw_entry.get("p") {
//                             Some(Ipld::Integer(x)) => *x as i32,
//                             _ => return Err("missing 'p' field in a MstTreeEntry")
//                         },
//                         keysuffix: match raw_entry.get("k") {
//                             Some(Ipld::Bytes(x)) => x.clone(),
//                             _ => return Err("missing 'k' field in a MstTreeEntry")
//                         },
//                         value: match raw_entry.get("v") {
//                             Some(Ipld::Link(x)) => *x,
//                             _ => return Err("missing 'v' field in a MstTreeEntry")
//                         }
//                     }
//                 );

//                 subtrees.push(match raw_entry.get("t") {
//                     Some(Ipld::Link(x)) => Some(*x),
//                     _ => None
//                 });
//             }

//             // Process left child if present
//             if let Some(Ipld::Link(left)) = block.get("l") {
//                 traverse(left, blocks, mst)?;
//             }

//             // Process all entries and their sub-trees
//             for (entry, subtree) in iter_two!(entries, subtrees) {
//                 mst.lookup.insert(&entry.value, )
//                 map.insert(entry.value, &entries);

//                 // Process sub-tree if present
//                 if let Some(tree) = subtree {
//                     process_node(tree, blocks, map)?;
//                 }
//             }

//             mst.nodes.push(entries);
//             let entries = &mst.nodes[mst.nodes.len() - 1];

//             // ...now, for every entry, we associate its CID `v` link with its containing
//             // vector index in the lookup map.
//             for entry in entries {
//                 if let Some(existing) = mst.lookup.insert(&entry.value, entries.len() - 1) {
//                     if existing != entries.len() - 1 {
//                         return Err("two MstTreeEntry's in different Node's have the same 'v' value");
//                     }
//                 }
//             }

//             return Ok(());
//         }
    
//         traverse(&root, blocks, &mut mst)?;

//         mst.lookup.shrink_to_fit();
        
//         if mst.lookup.is_empty() {
//             return Err("no MST nodes");
//         }

//         return Ok(mst);
//     }
// }

// pub fn build_mst_lookup<'a>(
//     mst_root: Cid,
//     blocks: &HashMap<&Cid, &Vec<u8>>
// ) -> Result<MstLookup<'a>, &'static str> {
//     let mut nodes: Vec<Vec<MstTreeEntry>> = Vec::with_capacity(blocks.len());
//     let mut lookup: HashMap<&'a Cid, usize> = HashMap::with_capacity(blocks.len());

//     fn process_node<'a>(
//         node_cid: Cid,
//         blocks: &HashMap<&'a Cid, &Vec<u8>>,
//         entries: &mut Vec<Vec<MstTreeEntry>>,
//         lookup: &mut HashMap<&'a Cid, usize>
//     ) -> Result<(), &'static str> {
//         let block = blocks.get(&node_cid);
//         if block.is_none() {
//             return Err("no block found for the given node CID");
//         }

//         let block: Result<Ipld, libipld::error::Error> = DagCborCodec.decode(block.unwrap());
//         if block.is_err() {
//             return Err("invalid MST block (DAG-CBOR might be malformed)");
//         }

//         let block = match block.unwrap() {
//             Ipld::Map(x) => x,
//             _ => return Err("invalid MST node type")
//         };

//         if block.len() != 2 || !block.contains_key("e") || !block.contains_key("l") {
//             return Err("invalid MST node structure");
//         }

//         let raw_entries = match block.get("e").unwrap() {
//             Ipld::List(x) => x,
//             _ => return Err("MST node's 'e' field is not a list")
//         };

//         let mut subtrees: Vec<Option<Cid>> = Vec::with_capacity(raw_entries.len());
//         let mut entries: Vec<MstTreeEntry> = Vec::with_capacity(raw_entries.len());
//         for raw_entry in raw_entries {
//             let raw_entry = match raw_entry {
//                 Ipld::Map(x) => x,
//                 _ => return Err("invalid MST tree entry type (expected a map)")
//             };

//             entries.push(
//                 MstTreeEntry {
//                     prefixlen: match raw_entry.get("p") {
//                         Some(Ipld::Integer(x)) => *x as i32,
//                         _ => return Err("missing 'p' field in a MstTreeEntry")
//                     },
//                     keysuffix: match raw_entry.get("k") {
//                         Some(Ipld::Bytes(x)) => x.clone(),
//                         _ => return Err("missing 'k' field in a MstTreeEntry")
//                     },
//                     value: match raw_entry.get("v") {
//                         Some(Ipld::Link(x)) => x,
//                         _ => return Err("missing 'v' field in a MstTreeEntry")
//                     }
//                 }
//             );

//             subtrees.push(match raw_entry.get("t") {
//                 Some(Ipld::Link(x)) => Some(*x),
//                 _ => None
//             });
//         }

//         // Process left child if present
//         if let Some(Ipld::Link(left)) = block.get("l") {
//             process_node(left, blocks, map)?;
//         }

//         // Process all entries and their sub-trees
//         for (entry, subtree) in iter_two!(entries, subtrees) {
//             map.insert(entry.value, &entries);

//             // Process sub-tree if present
//             if let Some(tree) = subtree {
//                 process_node(tree, blocks, map)?;
//             }
//         }

//         Ok(())
//     }

//     // Start traversal from root
//     process_node(mst_root, blocks, &mut map)?;

//     map.shrink_to_fit();
    
//     if map.is_empty() {
//         return Err("no MST nodes");
//     }

//     Ok(map)
// }

// /// Creates a `HashMap`, which maps CIDs to tree entry arrays that contain them.
// /// This is a n:1 relationship (unique keys, duplicate values). This also allows
// /// to see if a record is disconnected from the MST. Such records should never be processed.
// pub fn build_mst_lookup<'a>(
//     mst_root: &Cid,
//     blocks: &'a HashMap<&Cid, &Ipld>
// ) -> Result<HashMap<&'a Cid, &'a Vec<Ipld>>, &'static str> {
//     let mut map: HashMap<&'a Cid, &'a Vec<Ipld>> = HashMap::with_capacity(blocks.len());

//     macro_rules! required_block {
//         ($cid:expr, $err:expr) => {
//             if let Some(x) = blocks.get($cid) { x } else {
//                 return Err($err);
//             }
//         };
//     }

//     let mut entry = required_block!(mst_root, "MST root block does not exist");
//     loop {

//     }

//     // for (_, block) in blocks {
//     //     // Make sure that this is a MST node
//     //     let block = match block {
//     //         Ipld::Map(x) => x,
//     //         _ => continue
//     //     };

//     //     if block.len() != 2 || !block.contains_key("e") || !block.contains_key("l") {
//     //         continue;
//     //     }

//     //     let entries = match block.get("e").unwrap() {
//     //         Ipld::List(x) => x,
//     //         _ => continue
//     //     };

//     //     for entry in entries {
//     //         let entry = match entry {
//     //             Ipld::Map(x) => x,
//     //             _ => return Err("an MST node's 'e' array has an element that isn't a map")
//     //         };

//     //         let value = match entry.get("v") {
//     //             Some(Ipld::Link(x)) => x,
//     //             None => return Err("a TreeEntry object did not have a 'v' field"),
//     //             _ => return Err("a TreeEntry object had a 'v' field with an unexpected type")
//     //         };

//     //         if map.insert(value, entries).is_some() {
//     //             // We overwrote a previous value! This shouldn't happen... this would
//     //             // mean that a CID belongs to two different tree nodes, somehow.
//     //             return Err("two different TreeEntry objects have the same 'v' value");
//     //         }
//     //     }
//     // }

//     map.shrink_to_fit();
    
//     if map.len() == 0 {
//         return Err("no MST nodes");
//     }

//     return Ok(map);
// }