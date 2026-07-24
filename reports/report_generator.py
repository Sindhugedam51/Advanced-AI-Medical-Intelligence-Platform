from datetime import datetime

def generate_medical_report(prediction, confidence):

    date = datetime.now().strftime("%d-%m-%Y")
    time = datetime.now().strftime("%H:%M:%S")

    if prediction == "PNEUMONIA":

        findings = (
            "The AI model detected radiographic features that are "
            "consistent with Pneumonia."
        )

        recommendation = """
• Consult a physician or radiologist immediately.
• Clinical correlation is recommended.
• Additional laboratory tests and CT scan may be considered.
• Follow prescribed treatment and medications.
"""

    else:

        findings = (
            "No radiographic evidence of Pneumonia was detected."
        )

        recommendation = """
• Continue maintaining a healthy lifestyle.
• Seek medical advice if symptoms persist.
• Routine health monitoring is recommended.
"""

    report = f"""
==========================================================
        ADVANCED AI MEDICAL INTELLIGENCE PLATFORM
==========================================================

Medical Report

Date:
{date}

Time:
{time}

----------------------------------------------------------

Disease Prediction:
{prediction}

Confidence Score:
{confidence:.2f}%

----------------------------------------------------------

Clinical Findings:

{findings}

----------------------------------------------------------

Model Explanation:

The CNN model analyzed the uploaded Chest X-ray image.

The Grad-CAM heatmap highlights the lung regions that
contributed most to the prediction.

----------------------------------------------------------

Recommendations:

{recommendation}

----------------------------------------------------------

Disclaimer:

This report has been generated automatically by an
Artificial Intelligence system.

It is intended only for educational and research
purposes and must not replace professional medical
diagnosis or treatment.

==========================================================
"""

    return report