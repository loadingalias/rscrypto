use cshake::CShake256 as Oracle;
use rscrypto::Kmac256 as Kmac;

const RATE: usize = 136;

include!("common/kmac.rs");
