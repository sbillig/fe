use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptLevel {
    O0,
    O1,
    Os,
    #[default]
    O2,
}

impl std::str::FromStr for OptLevel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "0" => Ok(OptLevel::O0),
            "1" => Ok(OptLevel::O1),
            "s" => Ok(OptLevel::Os),
            "2" => Ok(OptLevel::O2),
            _ => Err(format!(
                "unknown optimization level: {s} (expected '0', '1', '2', or 's')"
            )),
        }
    }
}

/// What a Sonatina EVM build compiles at: the level's profile, or with
/// `verified` Sonatina's verified profile at the level (`--verified`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Optimization {
    pub level: OptLevel,
    pub verified: bool,
}

impl Optimization {
    /// `level`, verified if `verified`. The verified profile is defined at
    /// `-O1` and `-Os`; `-O0` is verified as it is.
    pub fn new(level: OptLevel, verified: bool) -> Result<Self, String> {
        match level {
            OptLevel::O2 if verified => {
                Err("`--verified` requires optimization level 0, 1 or s".to_string())
            }
            OptLevel::O0 => Ok(level.into()),
            _ => Ok(Self { level, verified }),
        }
    }
}

impl From<OptLevel> for Optimization {
    fn from(level: OptLevel) -> Self {
        Self {
            level,
            verified: false,
        }
    }
}

impl fmt::Display for OptLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OptLevel::O0 => write!(f, "0"),
            OptLevel::O1 => write!(f, "1"),
            OptLevel::Os => write!(f, "s"),
            OptLevel::O2 => write!(f, "2"),
        }
    }
}
