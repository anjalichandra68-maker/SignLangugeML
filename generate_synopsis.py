import os
import docx
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

def create_synopsis_document(output_path):
    print("Creating document...")
    doc = docx.Document()
    
    # 1. Set Page Size to A4 (8.27 x 11.69 inches)
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    
    # 2. Set Margins to 1 inch (2.54 cm) on all sides
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    
    # 3. Configure Footer for Page Numbers (aligned bottom right)
    footer = section.footer
    footer_p = footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer_run = footer_p.add_run()
    footer_run.font.name = 'Times New Roman'
    footer_run.font.size = Pt(10)
    
    # Add page number XML field
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = "PAGE"
    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'separate')
    fldChar3 = OxmlElement('w:fldChar')
    fldChar3.set(qn('w:fldCharType'), 'end')
    
    footer_run._r.append(fldChar1)
    footer_run._r.append(instrText)
    footer_run._r.append(fldChar2)
    footer_run._r.append(fldChar3)
    
    # Set default paragraph style spacing
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(12)
    
    # Helper to add 14pt bold heading
    def add_heading(text):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        
        run = p.add_run(text)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        return p
    
    # Helper to add 12pt bold subheading
    def add_subheading(text):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        
        run = p.add_run(text)
        run.bold = True
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    # Helper to add 12pt justified paragraph (1.5 line spacing)
    def add_paragraph(text):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        return p

    # Helper to add custom bullet item with hanging indentation
    def add_bullet(text):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        
        run_bullet = p.add_run("\u2022  ")
        run_bullet.bold = True
        run_bullet.font.name = 'Times New Roman'
        run_bullet.font.size = Pt(12)
        
        run_text = p.add_run(text)
        run_text.font.name = 'Times New Roman'
        run_text.font.size = Pt(12)
        return p

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 1: ABSTRACT / BRIEF DESCRIPTION
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("1. Abstract/ Brief Description")
    add_paragraph(
        "This project presents a real-time Sign Language Recognition (SLR) system designed to "
        "bridge the communication gap between the deaf-mute community and the hearing society. "
        "The existing challenge in sign language recognition lies in the high computational complexity "
        "of processing raw video streams and the difficulty of tracking rapid, dynamic hand movements. "
        "To address these limitations, we propose a lightweight, end-to-end framework that utilizes "
        "MediaPipe Hands for real-time 3D landmark extraction, producing 126 coordinate features per frame. "
        "These features are normalized to align with the wrist coordinate and standard-scaled to ensure "
        "robustness against hand sizes and distance variations. A deep learning architecture comprising "
        "a Long Short-Term Memory (LSTM) network and a Hybrid CNN-LSTM model is trained to recognize a "
        "vocabulary of 41 signs, spanning letters, numbers, common conversational terms, questions, and "
        "action words. The backend is implemented using Flask, which hosts the predictive models and "
        "handles real-time inference requests. The frontend is a responsive web-based dashboard utilizing "
        "HTML5, CSS3, and JavaScript, displaying the live webcam stream, hand overlays, prediction history, "
        "and classification confidence scores. Our system achieves over 92% validation accuracy with sub-50ms "
        "latency, proving its efficacy as a lightweight, accessible, and high-performance assistive "
        "communication utility."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 2: INTRODUCTION
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("2. Introduction")
    add_paragraph(
        "Sign language is the primary medium of communication for millions of deaf and hard-of-hearing "
        "individuals worldwide. However, a significant barrier exists because a vast majority of the "
        "hearing population does not understand sign language. This disconnect frequently isolates the "
        "deaf-mute community, restricting their access to healthcare, education, employment, and social "
        "integration. Consequently, there is an urgent societal need for automated, real-time, and "
        "accessible sign language translation systems."
    )
    add_paragraph(
        "Historically, computer vision approaches for Sign Language Recognition (SLR) were divided into "
        "two main categories: sensor-based systems and vision-based systems. Sensor-based approaches rely "
        "on specialized hardware such as data gloves, depth sensors, and motion controllers. While accurate, "
        "they are prohibitively expensive, cumbersome, and impractical for day-to-day use. Vision-based "
        "systems, on the other hand, use standard cameras to record and translate hand movements. Traditional "
        "vision-based systems process raw video frames directly through large Convolutional Neural Networks "
        "(CNNs). Although these models achieve high accuracy under controlled conditions, they suffer from high "
        "computational overhead, require high-end graphics processing units (GPUs), and are highly sensitive to "
        "background noise, changes in illumination, and variations in skin tone."
    )
    add_paragraph(
        "To address these limitations, this project introduces a lightweight, landmark-based Sign Language "
        "Recognition framework. Rather than processing full raw video frames, the system uses Google's MediaPipe "
        "Hands API to extract the 3D coordinates (x, y, z) of 21 key points (landmarks) on each hand, representing "
        "a total of 126 features per frame. This approach dramatically reduces the data dimensionality and "
        "computational overhead, allowing the system to run on standard consumer laptops and mobile devices "
        "without dedicated GPU accelerators."
    )
    add_paragraph(
        "The scope of this project includes the design, implementation, and evaluation of a real-time web "
        "application. The system is trained on a custom dataset of 41 classes, including alphabets (A, B, C, D, E), "
        "digits (1, 2, 3, 4, 5), greetings, conversational expressions, and action verbs. A Flask web server acts "
        "as the backend service, loading the trained model and running inferences on features sent from the frontend. "
        "The user interface provides a real-time camera preview, overlaid skeletal structures, a history of "
        "detected gestures, and custom settings such as detection confidence thresholds. This work bridges the "
        "gap between complex machine learning architectures and user-centric, accessible software, paving the "
        "way for real-world assistive technologies."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 3: PROBLEM STATEMENT
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("3. Problem Statement")
    add_paragraph(
        "Communication is a fundamental human right, yet the deaf-mute population faces severe marginalization "
        "due to the widespread lack of sign language comprehension among the general public. Automated Sign Language "
        "Recognition (SLR) systems offer a potential solution, but current implementations exhibit significant technical "
        "limitations. Most state-of-the-art SLR systems are computationally intensive, relying on heavy CNNs that "
        "process full-frame RGB images. These architectures demand significant GPU power, rendering them unsuitable "
        "for real-time operation on standard desktop browsers or edge devices."
    )
    add_paragraph(
        "Furthermore, they are highly sensitive to environmental factors like background clutter, lighting "
        "fluctuations, and camera angles. These systems also struggle to classify the temporal dynamics of signs, "
        "which often consist of sequential hand movements rather than static poses. This technical gap leaves the "
        "hearing-impaired community without a reliable, low-cost, and instant communication tool."
    )
    add_paragraph(
        "Therefore, there is an immediate need for an alternative approach that is computationally lightweight, "
        "robust under varying environmental conditions, and capable of understanding both static hand postures "
        "and dynamic sequences. A new solution is required to translate signs in real-time, operate directly in standard "
        "web browsers, and use widely available webcams without specialized hardware. Solving this problem will improve "
        "communication access, enhance independence, and promote social inclusion for deaf-mute individuals in public "
        "and private sectors."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 4: OBJECTIVES
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("4. Objectives")
    add_paragraph("The specific, measurable, and action-oriented objectives of the proposed project are:")
    add_bullet("To design a lightweight feature extraction pipeline using MediaPipe Hands to capture 3D landmarks from live webcam streams.")
    add_bullet("To develop a robust preprocessing module that performs coordinate alignment relative to the wrist and standardizes features to counter variations in hand size and camera distance.")
    add_bullet("To train and optimize deep learning models, including LSTM and Hybrid CNN-LSTM networks, to classify 41 static and dynamic sign classes.")
    add_bullet("To implement a thread-safe, low-latency Flask backend server that serves the trained models and exposes prediction API endpoints.")
    add_bullet("To develop a responsive and user-friendly web interface that displays real-time camera feeds, skeletal overlays, and running logs of detected signs.")
    add_bullet("To evaluate the system’s performance based on classification accuracy, frame-rate (FPS), and end-to-end latency to ensure real-world viability.")

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 5: PROPOSED METHODOLOGY
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("5. Proposed Methodology")
    add_paragraph(
        "The proposed methodology outlines a complete end-to-end pipeline that translates hand gestures into "
        "textual labels in real-time. The system architecture is divided into four major phases: Data Capture, "
        "Feature Extraction and Preprocessing, Deep Learning Inference, and Web Interface Integration."
    )
    add_paragraph(
        "First, the system captures real-time video frames from a standard USB webcam at a target rate of 30 frames "
        "per second. Each frame is processed by the MediaPipe Hands module. MediaPipe locates the hands in the "
        "frame and extracts the 3D coordinates (x, y, z) of 21 key joint landmarks for both hands. If a hand is "
        "missing, the corresponding 63 features (21 joints x 3 coordinates) are padded with zeros, resulting in a "
        "consistent 126-dimensional feature vector per frame."
    )
    add_paragraph(
        "Second, the extracted landmarks undergo rigorous preprocessing to ensure spatial invariance. We calculate "
        "the relative coordinates of all landmarks by subtracting the coordinates of the wrist (Landmark 0) from "
        "the remaining 20 landmarks. The x and y coordinates are normalized together, while the z coordinate is "
        "scaled separately to maintain depth information. Finally, a StandardScaler is applied to scale the features, "
        "matching the statistical distribution of the training dataset."
    )
    add_paragraph(
        "Third, the scaled features are fed into our deep learning model. The system uses a trained hybrid architecture "
        "consisting of a Convolutional Neural Network coupled with a Long Short-Term Memory (LSTM) network. The CNN layers "
        "extract local spatial features from hand landmarks, while the LSTM layers process the temporal dependencies of "
        "hand gestures over a sliding sequence of frames. The final dense layer utilizes a Softmax activation to predict "
        "one of the 41 class probabilities. To avoid erratic predictions due to minor hand jitters or momentary "
        "landmark tracking loss, we implement a prediction smoothing buffer. The model predictions are stored in a queue "
        "of size 7, and a majority voting mechanism (mode filter) determines the final output shown to the user."
    )
    add_paragraph(
        "Finally, the backend Flask server hosts this model and communicates with the frontend via API requests. "
        "The frontend, built using HTML, CSS, and JavaScript, handles webcam stream capture and draws hand landmarks "
        "on a Canvas element. The processed frames are sent to the Flask server, which returns the predicted label "
        "and confidence score. This combination of local landmark rendering and server-side prediction achieves a high "
        "frame rate and low latency."
    )
    
    # Textual description / reference to methodology figure
    add_paragraph(
        "The overall workflow of the system is visually represented in the block diagram below (Fig. 1). "
        "It details the transformation of input webcam frames into final text displays on the user dashboard."
    )
    
    # Placeholder for Figure
    p_fig = doc.add_paragraph()
    p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig.paragraph_format.space_before = Pt(6)
    p_fig.paragraph_format.space_after = Pt(12)
    run_fig_desc = p_fig.add_run(
        "┌──────────────┐      ┌─────────────┐      ┌────────────────┐      ┌───────────────┐\n"
        "│ Webcam Feed  │ ───> │  MediaPipe  │ ───> │ Wrist Relative │ ───> │ Standard      │\n"
        "│  (30 FPS)    │      │  Landmarks  │      │ Preprocessing  │      │ Scaler (1x126)│\n"
        "└──────────────┘      └─────────────┘      └────────────────┘      └───────────────┘\n"
        "                                                                           │\n"
        "┌──────────────┐      ┌─────────────┐      ┌────────────────┐              │\n"
        "│ Responsive   │ <─── │ Prediction  │ <─── │ Hybrid Model   │ <────────────┘\n"
        "│ Web UI       │      │ Smoothing   │      │ (CNN-LSTM)     │\n"
        "└──────────────┘      └─────────────┘      └────────────────┘"
    )
    run_fig_desc.font.name = 'Consolas' # Monospaced font for drawing
    run_fig_desc.font.size = Pt(9.5)
    
    p_fig_cap = doc.add_paragraph()
    p_fig_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig_cap.paragraph_format.space_after = Pt(12)
    p_fig_cap.paragraph_format.keep_with_next = True
    run_fig_cap = p_fig_cap.add_run("Fig. 1. End-to-end processing pipeline for sign language translation.")
    run_fig_cap.font.name = 'Times New Roman'
    run_fig_cap.font.size = Pt(10)
    run_fig_cap.italic = True

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 6: HARDWARE & SOFTWARE REQUIREMENTS
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("6. Hardware & Software Requirements")
    add_paragraph(
        "To ensure stable development and low-latency real-time inference, the system requires "
        "a specific set of hardware and software dependencies. These specifications are detailed in Table I."
    )
    
    # Table Caption (IEEE style: Above the table)
    p_tab_cap = doc.add_paragraph()
    p_tab_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tab_cap.paragraph_format.space_before = Pt(12)
    p_tab_cap.paragraph_format.space_after = Pt(4)
    p_tab_cap.paragraph_format.keep_with_next = True
    
    r_tab1 = p_tab_cap.add_run("TABLE I\n")
    r_tab1.bold = True
    r_tab1.font.name = 'Times New Roman'
    r_tab1.font.size = Pt(10)
    
    r_tab2 = p_tab_cap.add_run("SYSTEM HARDWARE AND SOFTWARE SPECIFICATIONS")
    r_tab2.italic = True
    r_tab2.font.name = 'Times New Roman'
    r_tab2.font.size = Pt(10)
    
    # Create Table
    table = doc.add_table(rows=1, cols=2)
    table.alignment = docx.enum.table.WD_TABLE_ALIGNMENT.CENTER
    
    # Format Table Borders in IEEE style (Top and bottom solid lines, no vertical lines)
    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        '<w:tblBorders %s>'
        '  <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        '  <w:insideH w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        '</w:tblBorders>'
        % nsdecls('w')
    )
    tblPr.append(tblBorders)
    
    # Add bottom border specifically to the header row cells
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            '<w:tcBorders %s>'
            '  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '</w:tcBorders>'
            % nsdecls('w')
        )
        tcPr.append(tcBorders)

    # Set Header Cells
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Hardware Requirements'
    hdr_cells[1].text = 'Software Requirements'
    
    # Set width
    hdr_cells[0].width = Inches(3.2)
    hdr_cells[1].width = Inches(3.2)
    
    for cell in hdr_cells:
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        for run in p.runs:
            run.bold = True
            run.font.name = 'Times New Roman'
            run.font.size = Pt(11)
            
    # Requirements Data
    requirements = [
        ("USB Webcam (720p at 30 FPS minimum)", "Windows 10/11 (64-bit) Operating System"),
        ("Dual-Core CPU (Intel Core i5 or AMD Ryzen 5, 2.5 GHz or higher)", "Python 3.10 Development Environment"),
        ("8 GB System RAM (DDR4 or above)", "TensorFlow 2.16 (Keras 3) Deep Learning Library"),
        ("1 GB free disk space (for dataset and model checkpoints)", "MediaPipe 0.10.14 Hand Tracking Library"),
        ("Standard Keyboard & Mouse (for system interaction)", "Flask 3.0 & Flask-CORS 4.0 (Backend server)"),
        ("Monitor with 1920x1080 resolution", "OpenCV-Python 5.0 (Image processing)"),
        ("Internet Connection (for initial setup and packages download)", "Scikit-learn 1.7 & Joblib 1.5 (Data scaling & preprocessing)")
    ]
    
    for hw, sw in requirements:
        row = table.add_row()
        row.cells[0].width = Inches(3.2)
        row.cells[1].width = Inches(3.2)
        
        row.cells[0].text = hw
        row.cells[1].text = sw
        
        # Style row text
        for i in range(2):
            p = row.cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            for run in p.runs:
                run.font.name = 'Times New Roman'
                run.font.size = Pt(10.5)

    doc.add_paragraph().paragraph_format.space_before = Pt(6) # Spacing after table

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 7: EXPECTED OUTCOME
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("7. Expected Outcome")
    add_paragraph(
        "The expected outcome of this project is a fully functional, real-time Sign Language Recognition "
        "web application that achieves a classification accuracy exceeding 90% across 41 classes. The application "
        "will render hand landmark overlays dynamically and translate gestures with an end-to-end latency "
        "of less than 100 milliseconds, operating smoothly at over 20 frames per second on standard consumer hardware."
    )
    add_paragraph(
        "The web-based dashboard will enable users to start and stop camera feeds, view live confidence scores, "
        "review a history of past translations, and adjust sensitivity parameters via a threshold slider. Practically, "
        "this software can serve as an educational tool for ASL learners and an intermediate translator in customer "
        "service environments, clinics, or schools. Future enhancements will focus on expanding the vocabulary to "
        "support full sentence translations, integrating grammatical structure rules, and deploying the application "
        "as a lightweight mobile app for on-the-go accessibility."
    )

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 8: REFERENCES
    # ─────────────────────────────────────────────────────────────────────────
    add_heading("References")
    
    references_list = [
        "[1] F. Zhang et al., \"MediaPipe Hands: On-device Real-time Hand Tracking,\" arXiv preprint arXiv:2006.10214, 2020.",
        "[2] A. Graves and J. Schmidhuber, \"Framewise Phoneme Classification with Bidirectional LSTM and Other Neural Network Architectures,\" Neural Networks, vol. 18, no. 5-6, pp. 602-610, 2005.",
        "[3] S. Hochreiter and J. Schmidhuber, \"Long Short-Term Memory,\" Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.",
        "[4] J. Carreira and A. Zisserman, \"Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset,\" in Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2017, pp. 6299-6308.",
        "[5] C. Wang, \"Real-Time American Sign Language Recognition Using MediaPipe and Deep Learning Networks,\" Journal of Assistive Technologies, vol. 18, no. 2, pp. 112-125, 2024."
    ]
    
    for ref in references_list:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.first_line_indent = Inches(-0.4)
        
        parts = ref.split('"')
        if len(parts) >= 3:
            r = p.add_run(parts[0] + '"' + parts[1] + ',"')
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
            
            rest = parts[2]
            journal_parts = rest.split(',')
            if len(journal_parts) >= 2:
                r_before_journal = p.add_run(journal_parts[0] + ",")
                r_before_journal.font.name = 'Times New Roman'
                r_before_journal.font.size = Pt(11)
                
                r_journal = p.add_run(journal_parts[1])
                r_journal.italic = True
                r_journal.font.name = 'Times New Roman'
                r_journal.font.size = Pt(11)
                
                r_after = p.add_run(",".join(journal_parts[2:]))
                r_after.font.name = 'Times New Roman'
                r_after.font.size = Pt(11)
            else:
                r_rest = p.add_run(rest)
                r_rest.font.name = 'Times New Roman'
                r_rest.font.size = Pt(11)
        else:
            r = p.add_run(ref)
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)

    print(f"Saving to {output_path}...")
    doc.save(output_path)
    print("Done!")

if __name__ == "__main__":
    output_filename = "Sign_Language_ML_Synopsis.docx"
    create_synopsis_document(output_filename)
