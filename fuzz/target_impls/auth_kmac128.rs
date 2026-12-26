use cshake::CShake128 as Oracle;
use rscrypto::Kmac128 as Kmac;

const RATE: usize = 168;

include!("common/kmac.rs");
