"""Generate the sample PDF used for the demo and the evaluation.

The handbook is for a made-up company, so every fact in it is fictional.
Run:  python scripts/make_sample_pdf.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "sample_docs" / "nimbus_labs_handbook.pdf"

PAGES = {
    "1. About Nimbus Labs": [
        "Nimbus Labs is a software company that builds workflow automation tools for small and "
        "medium-sized businesses. The company was founded in 2019 in Pune, India, by Arjun Mehta and "
        "Kavya Rao. Today Nimbus Labs has around 140 employees across engineering, design, sales and "
        "customer success.",
        "Our mission is to give every small business the kind of automation that used to be available "
        "only to large enterprises. Our flagship product, FlowDesk, connects email, spreadsheets and "
        "CRMs so that repetitive tasks run on their own.",
        "Standard office hours are 10:00 AM to 6:00 PM, Monday to Friday. Core collaboration hours are "
        "11:00 AM to 4:00 PM; all meetings should be scheduled inside this window so that people who "
        "start early or late can still attend. The company is closed on national holidays and on the "
        "12 festival holidays published by HR every December.",
        "This handbook explains the main policies that apply to all full-time employees. Interns and "
        "contractors should check their offer letter, because some benefits (such as the learning budget) "
        "apply only to full-time staff.",
    ],
    "2. Leave Policy": [
        "Every full-time employee receives 24 days of paid leave per calendar year, credited at the rate "
        "of 2 days per month. In addition, employees get 8 days of sick leave per year. Sick leave of more "
        "than 2 consecutive days requires a medical certificate.",
        "Unused paid leave can be carried forward to the next year, up to a maximum of 10 days. Any "
        "balance above 10 days lapses on 31 December. Sick leave cannot be carried forward.",
        "Planned leave must be applied for at least 7 days in advance through the PeopleDesk HR portal and "
        "approved by your reporting manager. For leave longer than 5 working days, apply at least 3 weeks "
        "in advance so the team can plan around it.",
        "Parental leave: birthing parents receive 26 weeks of paid maternity leave. Non-birthing parents "
        "receive 4 weeks of paid parental leave, which can be taken any time in the first 6 months after "
        "the child's birth or adoption.",
    ],
    "3. Hybrid and Remote Work": [
        "Nimbus Labs follows a hybrid work model. Employees work from the Pune office three days a week "
        "- Tuesday, Wednesday and Thursday - and may work from home on Monday and Friday. Teams may agree "
        "on different office days with approval from their department head.",
        "Employees who are hired as fully remote must live in India and must visit the Pune office at "
        "least once per quarter for team planning. Travel for these visits is paid by the company.",
        "To support home working, every employee receives an internet allowance of Rs. 1,500 per month, "
        "paid with the monthly salary. The company provides a laptop and one external monitor. Other home "
        "office equipment is not reimbursed.",
        "All company equipment must be returned within 5 working days of an employee's last working day. "
        "The full and final settlement is processed only after the equipment has been returned and checked "
        "by the IT team.",
    ],
    "4. Expenses and Travel": [
        "Business expenses must be submitted through the PeopleDesk portal within 30 days of the expense, "
        "with a clear photo or PDF of the receipt. Claims submitted later than 30 days will not be "
        "reimbursed except with written approval from Finance.",
        "Meal expenses during domestic business travel are covered up to Rs. 800 per day. Hotel stays are "
        "covered up to Rs. 5,000 per night in metro cities and Rs. 3,500 per night in other cities. All "
        "flights must be booked in economy class through the company travel desk.",
        "Any single expense above Rs. 10,000 needs approval from your manager before the money is spent. "
        "Approved claims are reimbursed in the next payroll cycle. Salaries and reimbursements are paid on "
        "the last working day of each month.",
        "Alcohol, personal entertainment, traffic fines and upgrades to business class are never reimbursed.",
    ],
    "5. Learning and Growth": [
        "Each full-time employee has an annual learning budget of Rs. 40,000. It can be used for online "
        "courses, certifications, books and conference tickets related to the employee's role. Unused "
        "budget does not carry forward to the next year.",
        "Employees may also take up to 2 paid conference days per year to attend industry events, in "
        "addition to their regular paid leave.",
        "New joiners are paired with a buddy from another team for their first 90 days through the Buddy "
        "Program. The buddy helps with tools, processes and introductions, and meets the new joiner at "
        "least once a week.",
        "The probation period for new employees is 6 months. Performance reviews take place twice a year, "
        "in April and October. Promotions and salary revisions are announced after the April review.",
    ],
    "6. IT and Security": [
        "All employees must turn on two-factor authentication (2FA) for their company email, GitHub and "
        "PeopleDesk accounts within their first week. Passwords must be at least 14 characters long and "
        "must be stored in the company password manager, 1Password.",
        "Company laptops are encrypted and managed by the IT team. Employees must not install pirated "
        "software or disable antivirus and automatic updates.",
        "Customer data must never be copied to personal devices or uploaded to public AI tools. Use only "
        "the approved internal AI assistant for any work that involves customer information.",
        "If you suspect a security incident - such as a lost laptop, a phishing email you clicked, or "
        "leaked credentials - report it to security@nimbuslabs.example within 1 hour. Reporting quickly "
        "is always better than staying silent; nobody is penalised for an honest mistake.",
    ],
    "7. Conduct and Contacts": [
        "Nimbus Labs expects everyone to treat colleagues, customers and partners with respect. "
        "Harassment and discrimination of any kind are not tolerated.",
        "Complaints about sexual harassment are handled by the Internal Committee under the POSH Act. The "
        "committee is chaired by Sunita Desai and can be reached at ic@nimbuslabs.example. Other "
        "workplace concerns can be raised confidentially at grievance@nimbuslabs.example.",
        "Questions about this handbook should go to the People team. The Head of People is Meera Iyer "
        "(people@nimbuslabs.example). IT support is available on the #it-help Slack channel from 9:00 AM "
        "to 8:00 PM on working days.",
        "This handbook was last updated in January 2026 and is reviewed every year.",
    ],
}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [Paragraph("Nimbus Labs Employee Handbook", styles["Title"])]
    for i, (heading, paragraphs) in enumerate(PAGES.items()):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(heading, styles["Heading1"]))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 8))
    SimpleDocTemplate(str(OUT), pagesize=A4, title="Nimbus Labs Employee Handbook").build(story)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
