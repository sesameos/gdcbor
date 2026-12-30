import_stdlib!();

use core::ops::{Add, Sub};

use jiff::{
    Timestamp,
    civil::{self, DateTime},
    tz::{Offset, TimeZone},
};

use crate::{
    CBOR, CBORTagged, CBORTaggedDecodable, CBORTaggedEncodable, Error, Result, TAG_DATE,
    TAG_NAME_DATE, Tag,
};

/// Nanoseconds in a second.
const NANOS: i32 = 1_000_000_000;

/// A CBOR-friendly representation of a date and time.
///
/// The `Date` type wraps a [`jiff::Timestamp`], an instant in UTC to the
/// nanosecond, and supports encoding and decoding to/from CBOR with tag 1,
/// following the CBOR date/time standard specified in [RFC 8949](https://www.rfc-editor.org/rfc/rfc8949.html#name-date-and-time-tag-1-and-co).
///
/// When encoded to CBOR, dates are represented as tag 1 followed by a numeric
/// value representing the number of seconds since (or before) the Unix epoch
/// (1970-01-01T00:00:00Z). The numeric value can be a positive or negative
/// integer, or a floating-point value for dates with fractional seconds.
///
/// A date is an instant of the years -9999 to 9999
/// ([`jiff::Timestamp::MIN`] to [`jiff::Timestamp::MAX`]). Tag 1 around any
/// other number, not-a-number and the infinities included, is refused as
/// [`Error::OutOfRange`].
///
/// # Features
///
/// - Supports UTC dates with optional fractional seconds
/// - Provides convenient constructors for common date creation patterns
/// - Implements the [`CBORTagged`], [`CBORTaggedEncodable`], and
///   [`CBORTaggedDecodable`] traits
/// - Supports arithmetic operations with durations and between dates
///
/// # Examples
///
/// ```
/// use dcbor::{Date, prelude::*};
///
/// // Create a date from a timestamp (seconds since Unix epoch)
/// let date = Date::from_timestamp(1675854714.0);
///
/// // Create a date from year, month, day
/// let date = Date::from_ymd(2023, 2, 8);
///
/// // Convert to CBOR
/// let cbor = CBOR::from(date);
///
/// // Decode from CBOR
/// let decoded_date: Date = cbor.try_into().unwrap();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Date(Timestamp);

impl Date {
    /// The date of `instant`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, jiff::Timestamp};
    ///
    /// let date = Date::from_instant(Timestamp::UNIX_EPOCH);
    /// assert_eq!(date.timestamp(), 0.0);
    /// ```
    pub const fn from_instant(instant: Timestamp) -> Self {
        Self(instant)
    }

    /// Creates a new `Date` from year, month, and day components.
    ///
    /// This method creates a new `Date` with the time set to 00:00:00 UTC.
    ///
    /// # Arguments
    ///
    /// * `year` - The year component (e.g., 2023)
    /// * `month` - The month component (1-12)
    /// * `day` - The day component (1-31)
    ///
    /// # Returns
    ///
    /// A new `Date` instance
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// // Create February 8, 2023
    /// let date = Date::from_ymd(2023, 2, 8);
    /// ```
    ///
    /// # Panics
    ///
    /// This method panics if the provided components do not form a valid date.
    pub fn from_ymd(year: i32, month: u32, day: u32) -> Self {
        Self::from_ymd_hms(year, month, day, 0, 0, 0)
    }

    /// Creates a new `Date` from year, month, day, hour, minute, and second
    /// components.
    ///
    /// # Arguments
    ///
    /// * `year` - The year component (e.g., 2023)
    /// * `month` - The month component (1-12)
    /// * `day` - The day component (1-31)
    /// * `hour` - The hour component (0-23)
    /// * `minute` - The minute component (0-59)
    /// * `second` - The second component (0-59)
    ///
    /// # Returns
    ///
    /// A new `Date` instance
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// // Create February 8, 2023, 15:30:45 UTC
    /// let date = Date::from_ymd_hms(2023, 2, 8, 15, 30, 45);
    /// ```
    ///
    /// # Panics
    ///
    /// This method panics if the provided components do not form a valid date
    /// and time.
    pub fn from_ymd_hms(
        year: i32,
        month: u32,
        day: u32,
        hour: u32,
        minute: u32,
        second: u32,
    ) -> Self {
        let civil = || {
            let part = |value: u32| i8::try_from(value).ok();
            let date =
                civil::Date::new(i16::try_from(year).ok()?, part(month)?, part(day)?).ok()?;
            let time = civil::Time::new(part(hour)?, part(minute)?, part(second)?, 0).ok()?;
            in_utc(DateTime::from_parts(date, time))
        };
        civil().expect("the components form a valid date and time")
    }

    /// Creates a new `Date` from seconds since (or before) the Unix epoch.
    ///
    /// This method creates a new `Date` representing the specified number of
    /// seconds since the Unix epoch (1970-01-01T00:00:00Z). Negative values
    /// represent times before the epoch.
    ///
    /// # Arguments
    ///
    /// * `seconds_since_unix_epoch` - Seconds from the Unix epoch (positive or
    ///   negative), which can include a fractional part for sub-second
    ///   precision
    ///
    /// # Returns
    ///
    /// A new `Date` instance
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// // Create a date from a timestamp
    /// let date = Date::from_timestamp(1675854714.0);
    ///
    /// // Create a date one second before the Unix epoch
    /// let before_epoch = Date::from_timestamp(-1.0);
    ///
    /// // Create a date with fractional seconds
    /// let with_fraction = Date::from_timestamp(1675854714.5);
    /// ```
    ///
    /// # Panics
    ///
    /// This method panics if the number is no instant a date holds. Use
    /// [`Date::try_from_timestamp`] for a number that is not known to be one.
    pub fn from_timestamp(seconds_since_unix_epoch: f64) -> Self {
        Self::try_from_timestamp(seconds_since_unix_epoch).expect("the number is a date's instant")
    }

    /// [`Date::from_timestamp`] of any number: the instant to the nearest
    /// nanosecond.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the number is not finite, or is an instant
    /// outside the years a date holds.
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, Error};
    ///
    /// assert_eq!(Date::try_from_timestamp(-0.5).unwrap().timestamp(), -0.5);
    /// assert!(matches!(
    ///     Date::try_from_timestamp(f64::NAN),
    ///     Err(Error::OutOfRange)
    /// ));
    /// ```
    pub fn try_from_timestamp(seconds_since_unix_epoch: f64) -> Result<Self> {
        if !seconds_since_unix_epoch.is_finite() {
            return Err(Error::OutOfRange);
        }
        // The cast truncates toward zero and saturates; a saturated count is
        // past the range, so it is refused below. Within the range the
        // subtraction is exact and the fraction has the number's own sign.
        let whole = seconds_since_unix_epoch as i64;
        let nanos = (seconds_since_unix_epoch - whole as f64) * f64::from(NANOS);
        let nearest = (if nanos < 0.0 {
            nanos - 0.5
        } else {
            nanos + 0.5
        }) as i32;
        Timestamp::from_nanosecond(i128::from(whole) * i128::from(NANOS) + i128::from(nearest))
            .map(Self)
            .map_err(|_| Error::OutOfRange)
    }

    /// Creates a new `Date` from a string containing an ISO-8601 (RFC-3339)
    /// date (with or without time).
    ///
    /// This method parses a string representation of a date or date-time in
    /// ISO-8601/RFC-3339 format and creates a new `Date` instance. It
    /// supports both full date-time strings (e.g., "2023-02-08T15:30:45Z")
    /// and date-only strings (e.g., "2023-02-08"). A date-time states its
    /// offset; without one it names no instant and is refused. The grammar is
    /// that of [`jiff::fmt::temporal`], a superset of RFC 3339. A leap second
    /// is read as the second before it.
    ///
    /// # Arguments
    ///
    /// * `value` - A string containing a date or date-time in ISO-8601/RFC-3339
    ///   format
    ///
    /// # Returns
    ///
    /// * `Ok(Date)` - A new `Date` instance if parsing succeeds
    /// * `Err` - If the string cannot be parsed as a valid date or date-time
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// // Parse a date-time string
    /// let date = Date::from_string("2023-02-08T15:30:45Z").unwrap();
    ///
    /// // Parse a date-only string (time will be set to 00:00:00)
    /// let date = Date::from_string("2023-02-08").unwrap();
    /// ```
    pub fn from_string(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if let Ok(instant) = value.parse() {
            return Ok(Self(instant));
        }
        // A format, not the civil date's own grammar, which reads a date-time
        // and drops its time.
        civil::Date::strptime("%Y-%m-%d", &value)
            .ok()
            .and_then(|date| in_utc(DateTime::from_parts(date, civil::Time::midnight())))
            .ok_or_else(|| Error::InvalidDate("Invalid date string".into()))
    }

    /// Creates a new `Date` containing the current date and time.
    ///
    /// # Returns
    ///
    /// A new `Date` instance representing the current UTC date and time
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// let now = Date::now();
    /// ```
    #[cfg(feature = "std")]
    pub fn now() -> Self {
        Self(Timestamp::now())
    }

    /// Creates a new `Date` containing the current date and time plus the given
    /// duration.
    ///
    /// # Arguments
    ///
    /// * `duration` - The duration to add to the current time
    ///
    /// # Returns
    ///
    /// A new `Date` instance representing the current UTC date and time plus
    /// the duration
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use dcbor::{Date, prelude::*};
    ///
    /// // Get a date 1 hour from now
    /// let one_hour_later =
    ///     Date::with_duration_from_now(Duration::from_secs(3600));
    /// ```
    #[cfg(feature = "std")]
    pub fn with_duration_from_now(duration: Duration) -> Self {
        Self::now() + duration
    }

    /// The instant this date is.
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::Date;
    ///
    /// let instant = Date::from_ymd(2023, 2, 8).instant();
    /// assert_eq!(instant.to_string(), "2023-02-08T00:00:00Z");
    /// ```
    pub const fn instant(self) -> Timestamp {
        self.0
    }

    /// Returns the `Date` as the number of seconds since the Unix epoch.
    ///
    /// This method converts the date to a floating-point number representing
    /// the number of seconds since the Unix epoch (1970-01-01T00:00:00Z).
    /// Negative values represent times before the epoch. The fractional
    /// part represents sub-second precision.
    ///
    /// # Returns
    ///
    /// Seconds since the Unix epoch as a `f64`
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// let date = Date::from_ymd(2023, 2, 8);
    /// let timestamp = date.timestamp();
    /// ```
    pub fn timestamp(&self) -> f64 {
        // Both parts have the instant's sign.
        self.0.as_second() as f64 + f64::from(self.0.subsec_nanosecond()) / f64::from(NANOS)
    }
}

/// The instant `civil` is in UTC, or none outside the years a date holds.
fn in_utc(civil: DateTime) -> Option<Date> {
    civil
        .to_zoned_datetime(TimeZone::UTC)
        .ok()
        .map(|zoned| Date(zoned.timestamp()))
}

// Support adding seconds as f64
impl Add<f64> for Date {
    type Output = Self;

    fn add(self, rhs: f64) -> Self::Output {
        Self::from_timestamp(self.timestamp() + rhs)
    }
}

// Support subtracting seconds as f64
impl Sub<f64> for Date {
    type Output = Self;

    fn sub(self, rhs: f64) -> Self::Output {
        Self::from_timestamp(self.timestamp() - rhs)
    }
}

// Support adding a duration, to the nanosecond
impl Add<Duration> for Date {
    type Output = Self;

    fn add(self, rhs: Duration) -> Self::Output {
        Self(self.0 + rhs)
    }
}

// Support subtracting a duration, to the nanosecond
impl Sub<Duration> for Date {
    type Output = Self;

    fn sub(self, rhs: Duration) -> Self::Output {
        Self(self.0 - rhs)
    }
}

// Support subtracting another date and returning the number of seconds as f64
impl Sub for Date {
    type Output = f64;

    fn sub(self, rhs: Self) -> Self::Output {
        self.timestamp() - rhs.timestamp()
    }
}

#[cfg(feature = "std")]
impl Default for Date {
    fn default() -> Self {
        Self::now()
    }
}

impl core::str::FromStr for Date {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        Self::from_string(value)
    }
}

impl TryFrom<&str> for Date {
    type Error = Error;

    fn try_from(value: &str) -> Result<Self> {
        Self::from_string(value)
    }
}

impl From<Timestamp> for Date {
    fn from(value: Timestamp) -> Self {
        Self::from_instant(value)
    }
}

/// Tag 1 around the timestamp: infallible, since a date's timestamp always
/// encodes and its tag is fixed. The tagged encoding
/// ([`CBORTaggedEncodable::tagged_cbor`]) agrees with it.
impl From<Date> for CBOR {
    fn from(value: Date) -> Self {
        CBOR::to_tagged_value(date_tag(), value.timestamp())
    }
}

/// A date's tag: 1, named `date` statically. The one definition its
/// `CBORTagged` list and its conversion read.
fn date_tag() -> Tag {
    Tag::with_static_name(TAG_DATE, TAG_NAME_DATE)
}

impl TryFrom<CBOR> for Date {
    type Error = Error;

    fn try_from(cbor: CBOR) -> Result<Self> {
        Self::from_tagged_cbor(cbor)
    }
}

/// Implementation of the `CBORTagged` trait for `Date`.
///
/// This implementation specifies that `Date` values are tagged with CBOR tag 1,
/// which is the standard CBOR tag for date/time values represented as seconds
/// since the Unix epoch per RFC 8949.
impl CBORTagged for Date {
    /// Returns the CBOR tags associated with the `Date` type.
    ///
    /// For dates, this is always tag 1, which is the standard CBOR tag for
    /// date/time values represented as seconds since the Unix epoch, named
    /// `date` statically: converting a date reads no tag store, so its tag
    /// and its name are the same whatever any store registers.
    ///
    /// # Returns
    ///
    /// A vector containing tag 1, named `date`
    fn cbor_tags() -> Vec<Tag> {
        vec![date_tag()]
    }
}

/// Implementation of the `CBORTaggedEncodable` trait for `Date`.
///
/// This implementation converts a `Date` to an untagged CBOR value
/// representing the number of seconds since the Unix epoch.
impl CBORTaggedEncodable for Date {
    /// Converts this `Date` to an untagged CBOR value.
    ///
    /// The date is converted to a numeric value representing the number of
    /// seconds since the Unix epoch. This value may be an integer or a
    /// floating-point number, depending on whether the date has fractional
    /// seconds.
    ///
    /// # Returns
    ///
    /// A CBOR value representing the timestamp; a timestamp always encodes.
    fn untagged_cbor(&self) -> Result<CBOR> {
        Ok(self.timestamp().into())
    }
}

/// Implementation of the `CBORTaggedDecodable` trait for `Date`.
///
/// This implementation creates a `Date` from an untagged CBOR value
/// representing seconds since the Unix epoch.
impl CBORTaggedDecodable for Date {
    /// Creates a `Date` from an untagged CBOR value.
    ///
    /// The CBOR value must be a numeric value (integer or floating-point)
    /// representing the number of seconds since the Unix epoch.
    ///
    /// # Arguments
    ///
    /// * `cbor` - The untagged CBOR value
    ///
    /// # Returns
    ///
    /// * `Ok(Date)` - A new `Date` instance if decoding succeeds
    /// * `Err` - If the CBOR value is not a number, or is one that is no
    ///   instant a date holds
    fn from_untagged_cbor(cbor: CBOR) -> Result<Self> {
        Self::try_from_timestamp(f64::try_from(cbor)?)
    }
}

/// Implementation of the `Display` trait for `Date`.
///
/// This implementation provides a string representation of a `Date` in ISO-8601
/// format. For dates with time exactly at midnight (00:00:00), only the date
/// part is shown. For other times, a full date-time string is shown.
impl fmt::Display for Date {
    /// Formats the `Date` as a string in ISO-8601 format.
    ///
    /// # Examples
    ///
    /// ```
    /// use dcbor::{Date, prelude::*};
    ///
    /// // A date at midnight will display as just the date
    /// let date = Date::from_ymd(2023, 2, 8);
    /// assert_eq!(date.to_string(), "2023-02-08");
    ///
    /// // A date with time will display as date and time
    /// let date = Date::from_ymd_hms(2023, 2, 8, 15, 30, 45);
    /// assert_eq!(date.to_string(), "2023-02-08T15:30:45Z");
    /// ```
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let civil = Offset::UTC.to_datetime(self.0);
        if civil.hour() == 0 && civil.minute() == 0 && civil.second() == 0 {
            write!(f, "{}", civil.date())
        } else {
            write!(f, "{:.0}", self.0)
        }
    }
}
