//! Interactive 9-Step Beginner Onboarding Workflow.

#[derive(Debug, Clone)]
pub struct OnboardingStep {
    pub index: usize,
    pub title: &'static str,
    pub instruction: &'static str,
    pub recommended_workspace: &'static str,
}

pub const ONBOARDING_STEPS: &[OnboardingStep] = &[
    OnboardingStep {
        index: 0,
        title: "1. Import a Video or Image",
        instruction: "Click 'Import Media' on Home or Media page to add video, image, or audio clips to your project bin.",
        recommended_workspace: "Media",
    },
    OnboardingStep {
        index: 1,
        title: "2. Place a Clip on the Timeline",
        instruction: "Drag or click 'Add to Timeline' on any media asset to place it onto Video Track V1.",
        recommended_workspace: "Edit",
    },
    OnboardingStep {
        index: 2,
        title: "3. Trim or Split Your Edit",
        instruction: "Move the playhead to where you want a cut and press Ctrl+B (Split Clip) or drag clip trim handles.",
        recommended_workspace: "Edit",
    },
    OnboardingStep {
        index: 3,
        title: "4. Apply a Glow or Visual Effect",
        instruction: "Search in Effects & Presets (try 'blue cinematic glow' or 'warm sunset color') and apply it to your clip or layer.",
        recommended_workspace: "Motion",
    },
    OnboardingStep {
        index: 4,
        title: "5. Add a Smooth Transition",
        instruction: "Pick a Transition such as Cross Dissolve, Glow Dissolve, or Whip Pan between timeline clips.",
        recommended_workspace: "Edit",
    },
    OnboardingStep {
        index: 5,
        title: "6. Style an Animated Title",
        instruction: "Add a Text Layer or adjust the Hero Title text, font size, drop shadow, or typewriter progress.",
        recommended_workspace: "Motion",
    },
    OnboardingStep {
        index: 6,
        title: "7. Balance Color & Check Scopes",
        instruction: "Adjust Exposure, Saturation, or Color Wheels in the Color workspace while watching live Waveform/Histogram scopes.",
        recommended_workspace: "Color",
    },
    OnboardingStep {
        index: 7,
        title: "8. Mix Audio Levels",
        instruction: "Open the Audio mixer to adjust track dB volume, stereo pan, or dialogue EQ filters.",
        recommended_workspace: "Audio",
    },
    OnboardingStep {
        index: 8,
        title: "9. Export Finished Video",
        instruction: "Choose 'YouTube 1080p H.264' or 'Web Fast MP4 720p' in Export and click Render to produce your validated file.",
        recommended_workspace: "Export",
    },
];

#[derive(Debug, Clone)]
pub struct OnboardingState {
    pub visible: bool,
    pub current_step: usize,
    pub completed: [bool; 9],
}

impl Default for OnboardingState {
    fn default() -> Self {
        Self {
            visible: true,
            current_step: 0,
            completed: [false; 9],
        }
    }
}

impl OnboardingState {
    pub fn mark_done(&mut self, step: usize) {
        if step < 9 {
            self.completed[step] = true;
            if self.current_step == step {
                while self.current_step < 8 && self.completed[self.current_step] {
                    self.current_step += 1;
                }
            }
        }
    }

    pub fn completed_count(&self) -> usize {
        self.completed.iter().filter(|&&c| c).count()
    }
}

