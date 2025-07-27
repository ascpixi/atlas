use std::collections::HashMap;

use libipld::prelude::Codec;
use libipld::{cbor::DagCborCodec, Cid, Ipld};

use crate::maybe;

/// Represents an MST entry, which is usually an element of the `e` array of an `MstNode`.
pub struct MstTreeEntry {
    pub prefixlen: i32, // "p"
    pub keysuffix: Vec<u8>, // "k"
    pub value: Cid
}

/// Provides a memory-efficient lookup of CIDs to the `e` arrays that contain `MstTreeEntry`
/// structures with said CIDs.
/// 
/// For example, this means that if we were to index the lookup
/// with key `x`, we would get an array of `MstTreeEntries` where one `MstTreeEntry` would have
/// a `value` CID value equal to `x`.
/// 
/// CIDs are not duplicated. The `lookup` hash-map references data from the `MstTreeEntry` arrays
/// themselves.
pub struct MstLookup {
    /// Encodes the 'e' fields of nodes, in arbitrary order. The values in the `lookup` map
    /// index into this vector.
    nodes: Vec<Vec<MstTreeEntry>>,

    /// Maps CIDs to indices into `nodes`.
    // This is a self-referential structure, and as such we use an unsafe pointer
    // here. `nodes` and `lookup` cannot outlive one another, and so this should
    // be fine.
    //
    // I couldn't for the life of me satisfy the borrow checker to acknowledge that
    // we are referencing data from `nodes`, so, if anyone wants to make a PR that will
    // remove unsafe code from this and satisfy the wild beast that is the borrow checker,
    // please be my guest <3
    lookup: HashMap<*const Cid, usize>
}

impl MstLookup {
    /// Gets the `e` (entries) value that holds an `MstTreeEntry`, with a `v` (value) field
    /// equal to `cid`.
    pub fn entries_for(&self, cid: &Cid) -> Option<&Vec<MstTreeEntry>> {
        let idx = self.lookup.get(&(cid as *const Cid))?;
        return Some(&self.nodes[*idx]);
    }

    /// Determines whether the MST contains an `MstTreeEntry` with the given CID.
    pub fn contains_key(&self, cid: &Cid) -> bool {
        return self.lookup.contains_key(&(cid as *const Cid));
    }

    /// Builds a new `MstLookup`.
    pub fn new(
        root: Cid,
        blocks: &HashMap<&Cid, &Vec<u8>>
    ) -> Result<MstLookup, String> {
        let mut mst = MstLookup {
            nodes: Vec::with_capacity(blocks.len()),
            lookup: HashMap::with_capacity(blocks.len())
        };

        // We use a non-recursive tree traversal approach.
        let mut stack: Vec<Cid> = vec!(root);

        while !stack.is_empty() {
            let cid = stack.pop().unwrap();
            let block = blocks.get(&cid);
            if block.is_none() {
                return Err(format!("no block found for CID {cid}"));
            }

            let block: Result<Ipld, libipld::error::Error> = DagCborCodec.decode(block.unwrap());
            if block.is_err() {
                let err = block.unwrap_err();
                return Err(format!("invalid MST block: {err}"));
            }

            let block = match block.unwrap() {
                Ipld::Map(x) => x,
                _ => return Err("invalid MST node type".to_owned())
            };

            if block.len() != 2 || !block.contains_key("e") || !block.contains_key("l") {
                return Err("invalid MST node structure".to_owned());
            }

            let raw_entries = match block.get("e").unwrap() {
                Ipld::List(x) => x,
                _ => return Err("MST node's 'e' field is not a list".to_owned())
            };

            // If we have a left child, queue it for processing.
            if let Some(Ipld::Link(left)) = block.get("l") {
                stack.push(*left);
            }

            // We now convert the IPLD representation of the MstTreeEntry[] to a non-dynamic
            // Rust one, which we will actually store in memory. We will discard the IPLD
            // afterwards.
            let mut entries: Vec<MstTreeEntry> = Vec::with_capacity(raw_entries.len());
            for raw_entry in raw_entries {
                let raw_entry = match raw_entry {
                    Ipld::Map(x) => x,
                    _ => return Err("invalid MST tree entry type (expected a map)".to_owned())
                };

                entries.push(
                    MstTreeEntry {
                        prefixlen: match raw_entry.get("p") {
                            Some(Ipld::Integer(x)) => *x as i32,
                            _ => return Err("missing 'p' field in a MstTreeEntry".to_owned())
                        },
                        keysuffix: match raw_entry.get("k") {
                            Some(Ipld::Bytes(x)) => x.clone(),
                            _ => return Err("missing 'k' field in a MstTreeEntry".to_owned())
                        },
                        value: match raw_entry.get("v") {
                            Some(Ipld::Link(x)) => *x,
                            _ => return Err("missing 'v' field in a MstTreeEntry".to_owned())
                        }
                    }
                );

                // If we have a sub-tree, let's queue it for processing as well.
                match raw_entry.get("t") {
                    Some(Ipld::Link(x)) => stack.push(*x),
                    _ => {} // no subtree
                };
            }

            // Now that we have the more memory-efficient Rust representation, append it
            // to our MST node list. Note that we don't add it to the lookup hash-map *yet*,
            // because the vector might need to change in size, and thus, be reallocated, which
            // causes copying.
            mst.nodes.push(entries);
        }

        mst.nodes.shrink_to_fit();

        // Now that we have all of the MST nodes in `mst.nodes`, and the vector will not be
        // re-allocated, we can safely create the hash-map lookup table.
        for node_idx in 0..mst.nodes.len() {
            for entry in &mst.nodes[node_idx] {
                mst.lookup.insert(&entry.value as *const Cid, node_idx);
            }
        }

        mst.lookup.shrink_to_fit();

        return Ok(mst);
    }

    /// Gets a record key of the record represented by the given CID.
    pub fn rkey_from_cid(&self, cid: &Cid) -> Result<String, String> {
        if !self.contains_key(&cid) {
            return Err("lookup did not contain the target CID".to_string());
        }
    
        let entries = self.entries_for(&cid).unwrap();
        if entries.len() == 0 || entries[0].prefixlen != 0 {
            return Err("either no MST entries, or the first one is invalid".to_string());
        }
    
        if entries[0].value == *cid {
            return maybe!(
                String::from_utf8(entries[0].keysuffix.clone()), |x| Ok(x),
                "invalid UTF-8 in 'k' in the first MST entry".to_string()
            );
        }
    
        let mut rkey = entries[0].keysuffix.clone();
    
        for i in 1..entries.len() {
            let entry = &entries[i];
    
            if rkey.len() < entry.prefixlen as usize {
                let rkey_len = rkey.len();
                let prefixlen = entry.prefixlen;
                return Err(format!("MST entry tries to take '{prefixlen}' bytes from the previous iteration, but we only have {rkey_len}"));
            }
    
            if entry.value == *cid {
                let utf8 = [&rkey[..entry.prefixlen as usize], &entry.keysuffix].concat();
                return maybe!(
                    String::from_utf8(utf8), |x| Ok(x),
                    format!("invalid UTF-8 in 'rkey + k' in the MST entry {i}")
                );
            }
    
            // Ensure we aren't on the last element beyond this point. If the above check failed,
            // this means that something is wrong with the lookup dictionary.
            if i == entries.len() - 1 {
                return Err("no 'v' value matched - is the lookup dictionary wrong?".to_string());
            }
    
            if entries[i + 1].prefixlen == entry.prefixlen {
                // If the next entry has the exact same 'prefixlen' value, we'd be overwriting
                // exactly what we would copy here, meaning the slicing and concatenation would
                // be redundant. Let's skip that.
                continue;
            }
    
            rkey = [&rkey[..entry.prefixlen as usize], &entry.keysuffix].concat();
        }
    
        return Err("could not match any MST sub-entry".to_string());
    }
}