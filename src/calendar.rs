//! CF-convention time decoding ("<unit> since <reference date>") for the
//! calendars ncview supports: standard/gregorian (mixed Julian/Gregorian),
//! proleptic_gregorian, julian, noleap/365_day, all_leap/366_day and 360_day.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Calendar {
    Standard,
    ProlepticGregorian,
    Julian,
    NoLeap,
    AllLeap,
    Day360,
}

impl Calendar {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "" | "standard" | "gregorian" => Self::Standard,
            "proleptic_gregorian" => Self::ProlepticGregorian,
            "julian" => Self::Julian,
            "noleap" | "365_day" | "no_leap" => Self::NoLeap,
            "all_leap" | "366_day" => Self::AllLeap,
            "360_day" => Self::Day360,
            _ => return None,
        })
    }

    /// Day number of a civil date in this calendar (arbitrary but consistent epoch).
    fn to_days(self, y: i64, m: i64, d: i64) -> i64 {
        match self {
            Self::ProlepticGregorian => jdn_gregorian(y, m, d),
            Self::Julian => jdn_julian(y, m, d),
            Self::Standard => {
                if (y, m, d) >= (1582, 10, 15) {
                    jdn_gregorian(y, m, d)
                } else {
                    jdn_julian(y, m, d)
                }
            }
            Self::NoLeap => y * 365 + CUM_NOLEAP[(m - 1) as usize] + d - 1,
            Self::AllLeap => y * 366 + CUM_LEAP[(m - 1) as usize] + d - 1,
            Self::Day360 => y * 360 + (m - 1) * 30 + d - 1,
        }
    }

    fn civil_from_days(self, n: i64) -> (i64, i64, i64) {
        match self {
            Self::ProlepticGregorian => civil_from_jdn_gregorian(n),
            Self::Julian => civil_from_jdn_julian(n),
            Self::Standard => {
                if n >= GREGORIAN_START_JDN {
                    civil_from_jdn_gregorian(n)
                } else {
                    civil_from_jdn_julian(n)
                }
            }
            Self::NoLeap => fixed_year(n, 365, &CUM_NOLEAP),
            Self::AllLeap => fixed_year(n, 366, &CUM_LEAP),
            Self::Day360 => {
                let y = n.div_euclid(360);
                let r = n.rem_euclid(360);
                (y, r / 30 + 1, r % 30 + 1)
            }
        }
    }
}

const GREGORIAN_START_JDN: i64 = 2_299_161; // 1582-10-15
const CUM_NOLEAP: [i64; 13] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365];
const CUM_LEAP: [i64; 13] = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366];

fn fixed_year(n: i64, len: i64, cum: &[i64; 13]) -> (i64, i64, i64) {
    let y = n.div_euclid(len);
    let r = n.rem_euclid(len);
    let m = (1..=12).find(|&m| r < cum[m]).unwrap_or(12);
    (y, m as i64, r - cum[m - 1] + 1)
}

fn jdn_gregorian(y: i64, m: i64, d: i64) -> i64 {
    let a = (14 - m).div_euclid(12);
    let y = y + 4800 - a;
    let m = m + 12 * a - 3;
    d + (153 * m + 2).div_euclid(5) + 365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) - 32045
}

fn jdn_julian(y: i64, m: i64, d: i64) -> i64 {
    let a = (14 - m).div_euclid(12);
    let y = y + 4800 - a;
    let m = m + 12 * a - 3;
    d + (153 * m + 2).div_euclid(5) + 365 * y + y.div_euclid(4) - 32083
}

fn civil_from_jdn_gregorian(j: i64) -> (i64, i64, i64) {
    let a = j + 32044;
    let b = (4 * a + 3).div_euclid(146_097);
    let c = a - 146_097 * b / 4;
    finish_civil(b * 100, c)
}

fn civil_from_jdn_julian(j: i64) -> (i64, i64, i64) {
    finish_civil(0, j + 32082)
}

fn finish_civil(century_years: i64, c: i64) -> (i64, i64, i64) {
    let d = (4 * c + 3).div_euclid(1461);
    let e = c - 1461 * d / 4;
    let m = (5 * e + 2).div_euclid(153);
    let day = e - (153 * m + 2) / 5 + 1;
    let month = m + 3 - 12 * (m / 10);
    let year = century_years + d - 4800 + m / 10;
    (year, month, day)
}

/// A decoded CF time axis: converts raw coordinate values to date strings.
#[derive(Debug, Clone)]
pub struct TimeAxis {
    calendar: Calendar,
    unit_seconds: f64,
    ref_days: i64,
    ref_seconds: f64,
}

impl TimeAxis {
    /// Parse a CF `units` attribute such as `"hours since 1900-01-01 00:00:0.0"`.
    pub fn parse(units: &str, calendar: Option<&str>) -> Option<Self> {
        let calendar = Calendar::parse(calendar.unwrap_or("standard"))?;
        let lower = units.trim().to_ascii_lowercase();
        let (unit, reference) = lower.split_once(" since ")?;
        let unit_seconds = match unit.trim() {
            "s" | "sec" | "secs" | "second" | "seconds" => 1.0,
            "min" | "mins" | "minute" | "minutes" => 60.0,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3600.0,
            "d" | "day" | "days" => 86400.0,
            _ => return None,
        };
        let (y, mo, d, secs) = parse_reference(reference)?;
        Some(Self {
            calendar,
            unit_seconds,
            ref_days: calendar.to_days(y, mo, d),
            ref_seconds: secs,
        })
    }

    pub fn format(&self, value: f64) -> String {
        if !value.is_finite() {
            return "NaN".into();
        }
        let total = (self.ref_seconds + value * self.unit_seconds).round();
        let day_offset = (total / 86400.0).floor();
        let mut sod = (total - day_offset * 86400.0) as i64;
        let (y, m, d) = self.calendar.civil_from_days(self.ref_days + day_offset as i64);
        let h = sod / 3600;
        sod %= 3600;
        format!("{y:04}-{m:02}-{d:02} {h:02}:{:02}:{:02}", sod / 60, sod % 60)
    }
}

/// Parse "YYYY-MM-DD[ T]hh:mm:ss[.fff][Z| tz]" (time part optional).
fn parse_reference(s: &str) -> Option<(i64, i64, i64, f64)> {
    let s = s.trim().replace('t', " ");
    let mut parts = s.split_whitespace();
    let date = parts.next()?;
    let neg = date.starts_with('-');
    let mut ymd = date.trim_start_matches('-').split('-');
    let mut y: i64 = ymd.next()?.parse().ok()?;
    if neg {
        y = -y;
    }
    let m: i64 = ymd.next().map_or(Some(1), |v| v.parse().ok())?;
    let d: i64 = ymd.next().map_or(Some(1), |v| v.parse().ok())?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let mut secs = 0.0;
    if let Some(time) = parts.next() {
        let time = time.trim_end_matches('z');
        let mut hms = time.split(':');
        let h: f64 = hms.next()?.parse().ok()?;
        let mi: f64 = hms.next().map_or(Some(0.0), |v| v.parse().ok())?;
        let se: f64 = hms.next().map_or(Some(0.0), |v| v.parse().ok())?;
        secs = h * 3600.0 + mi * 60.0 + se;
    }
    Some((y, m, d, secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(units: &str, cal: &str, v: f64) -> String {
        TimeAxis::parse(units, Some(cal)).unwrap().format(v)
    }

    #[test]
    fn gregorian_hours() {
        assert_eq!(
            fmt("hours since 1900-01-01 00:00:0.0", "standard", 1_051_896.0),
            "2020-01-01 00:00:00"
        );
        assert_eq!(fmt("days since 2000-01-01", "gregorian", 59.5), "2000-02-29 12:00:00");
    }

    #[test]
    fn standard_calendar_gregorian_switch() {
        assert_eq!(fmt("days since 1582-10-04", "standard", 1.0), "1582-10-15 00:00:00");
        assert_eq!(
            fmt("days since 1582-10-04", "proleptic_gregorian", 1.0),
            "1582-10-05 00:00:00"
        );
        assert_eq!(fmt("days since 1582-10-04", "julian", 1.0), "1582-10-05 00:00:00");
    }

    #[test]
    fn model_calendars() {
        assert_eq!(fmt("days since 2000-01-01", "noleap", 59.0), "2000-03-01 00:00:00");
        assert_eq!(fmt("days since 2000-01-01", "noleap", 365.0), "2001-01-01 00:00:00");
        assert_eq!(fmt("days since 2001-01-01", "all_leap", 59.0), "2001-02-29 00:00:00");
        assert_eq!(fmt("days since 2000-01-01", "360_day", 59.0), "2000-02-30 00:00:00");
        assert_eq!(fmt("days since 2000-01-01", "360_day", 360.0), "2001-01-01 00:00:00");
    }

    #[test]
    fn negative_offsets_and_iso_reference() {
        assert_eq!(
            fmt("seconds since 1970-01-01T00:00:00Z", "standard", -1.0),
            "1969-12-31 23:59:59"
        );
        assert_eq!(
            fmt("minutes since 2010-06-15 12:30", "standard", 30.0),
            "2010-06-15 13:00:00"
        );
    }

    #[test]
    fn rejects_unsupported() {
        assert!(TimeAxis::parse("meters", None).is_none());
        assert!(TimeAxis::parse("days since 2000-01-01", Some("lunar")).is_none());
    }
}
