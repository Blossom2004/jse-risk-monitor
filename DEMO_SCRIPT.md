# Two-minute live demo

Before the defence: start the app, open **Home**, keep the browser at full screen. Do not start the replay in advance.

| Time | Page | Do | Say |
|---|---|---|---|
| 0:00 | Home | Point at the four figures, then click **Start the tour**. | “1,715 trading sessions, a next-session forecast of 40.85 %, 80 events streamed in Fabric, 16 cloud services. Every box below opens its page.” |
| 0:15 | Processing → Real time | Click **Start producer**. Wait 5 seconds. | “This is the same producer that feeds Eventstream: one event per second, replaying history, labelled simulated. The health light is green.” |
| 0:35 | Processing → Real time | Click **Stop (outage)**. Wait 10 seconds. | “I simulate an outage. After ten seconds the light turns red: it is the same rule as our KQL dashboard in Fabric, which uses 60 seconds.” |
| 0:55 | Inference → Check a past date | Drag the slider to mid-March 2020. | “Here we ask the registered model what it forecast at that close, and compare with what really happened. The verdict says whether the risk limit held.” |
| 1:20 | Inference → Next session | Show the gauge and the formula. | “For the session after 10 November, HAR forecasts 40.85 %, against 25.5 % realised; the formula shows exactly how.” |
| 1:35 | Monitoring | Show the five health cards. | “Five layers are watched. The stream is red because I just stopped it; the model is amber because the last quarter favours the baseline, which triggers re-training.” |
| 1:50 | Evidence | Click **Enlarge** on one Real time screenshot. | “Everything you saw also runs in Azure and Fabric; these are the screenshots from the real environment.” |

If Fabric is down on the day, this demo is unchanged: the application runs from the same snapshot and model code.
