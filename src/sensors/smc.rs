//! The public IOKit transport carries a private AppleSMC user-client ABI.
//! Keep both the selector and the set of possible operations closed here.

use io_kit_sys::{
    IOConnectCallStructMethod, IOObjectRelease, IOServiceClose, IOServiceGetMatchingService,
    IOServiceMatching, IOServiceOpen, types::io_connect_t,
};
use mach2::traps::mach_task_self;
use std::{mem::offset_of, ptr};

pub(super) struct Connection(io_connect_t);

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Metadata {
    length: u32,
    kind: u32,
    attributes: u8,
    padding: [u8; 3],
}

// Explicitly initialize even the unused fields and padding sent to the kernel.
#[derive(Default)]
#[repr(C)]
struct Packet {
    name: u32,
    version_and_limits: [u8; 24],
    metadata: Metadata,
    result: u8,
    status: u8,
    command: u8,
    reserved: [u8; 5],
    value: [u8; 32],
}

const _: () = {
    assert!(size_of::<Packet>() == 80);
    assert!(offset_of!(Packet, command) == 42);
    assert!(offset_of!(Packet, value) == 48);
};

#[derive(Clone, Copy)]
pub(super) struct Key {
    name: u32,
    metadata: Metadata,
}

enum Read {
    Metadata([u8; 4]),
    Value(Key),
}

impl Connection {
    pub(super) fn open() -> Option<Self> {
        // SAFETY: matching consumes the dictionary. Release the resulting service even
        // when access is denied; only a successful open transfers a port to Self.
        unsafe {
            let matching = IOServiceMatching(c"AppleSMCKeysEndpoint".as_ptr());
            if matching.is_null() {
                return None;
            }
            let service = IOServiceGetMatchingService(0, matching);
            if service == 0 {
                return None;
            }
            let mut port = 0;
            let result = IOServiceOpen(service, mach_task_self(), 0, &mut port);
            IOObjectRelease(service);
            (result == 0 && port != 0).then(|| Self(port))
        }
    }

    fn request(&self, read: Read) -> Option<Packet> {
        let mut input = Packet::default();
        match read {
            Read::Metadata(name) => {
                input.command = 9;
                input.name = u32::from_be_bytes(name);
            }
            Read::Value(key) => {
                input.command = 5;
                input.name = key.name;
                input.metadata = key.metadata;
            }
        }
        let mut output = Packet::default();
        let mut length = size_of::<Packet>();
        // SAFETY: the borrowed port and both non-overlapping, fully initialized
        // packets are live for this synchronous call. All bit patterns are valid.
        let status = unsafe {
            IOConnectCallStructMethod(
                self.0,
                2,
                ptr::from_ref(&input).cast(),
                size_of::<Packet>(),
                ptr::from_mut(&mut output).cast(),
                &mut length,
            )
        };
        // An absent key can return IOKit success but firmware result 0x84.
        (status == 0 && length == size_of::<Packet>() && output.result == 0).then_some(output)
    }

    pub(super) fn float_key(&self, name: [u8; 4]) -> Option<Key> {
        let metadata = self.request(Read::Metadata(name))?.metadata;
        (metadata.length == 4 && metadata.kind == u32::from_be_bytes(*b"flt ")).then_some(Key {
            name: u32::from_be_bytes(name),
            metadata,
        })
    }

    pub(super) fn value(&self, key: Key) -> Option<f64> {
        let packet = self.request(Read::Value(key))?;
        let value = f32::from_le_bytes(packet.value[..4].try_into().ok()?);
        value.is_finite().then_some(f64::from(value))
    }

    pub(super) fn fan_count(&self) -> Option<u8> {
        let metadata = self.request(Read::Metadata(*b"FNum"))?.metadata;
        if metadata.length != 1 || metadata.kind != u32::from_be_bytes(*b"ui8 ") {
            return None;
        }
        let count = self
            .request(Read::Value(Key {
                name: u32::from_be_bytes(*b"FNum"),
                metadata,
            }))?
            .value[0];
        // Fan keys use a single decimal index.
        (count <= 10).then_some(count)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: Self owns the one successful IOServiceOpen reference.
        unsafe { IOServiceClose(self.0) };
    }
}
