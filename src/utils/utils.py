import time
from datetime import datetime

from src.logging.config_log import debug_log, error_log
import markdown
import re
import textwrap
from sqlalchemy import text
from bs4 import BeautifulSoup
import html2text

def generate_detailed_breakdown_table(teammembers_df):

    rows = []
    serial = 1

    for _, row in teammembers_df.iterrows():
        role = row.get('projectRole', 'TBD') or 'TBD'
        hours = row.get('totalHours')
        rate = row.get('hourlyrate')
        cost = row.get('totalcost') or row.get('s_total_cost')

        # Infer missing values if possible
        if cost is None and hours is not None and rate is not None:
            cost = hours * rate
        elif rate is None and hours and cost:
            rate = cost / hours if hours else None
        elif hours is None and rate and cost:
            hours = cost / rate if rate else None

        # For this implementation, we'll assume all hours are FTE hours
        # and all costs are FTE costs since we don't have subcon data
        fte_hours = hours
        fte_cost = cost
        subcon_hours = 0  # Default to 0 for subcon hours
        subcon_cost = 0   # Default to 0 for subcon cost
        total_hours = fte_hours  # Total hours is same as FTE hours if no subcon
        total_cost = fte_cost    # Total cost is same as FTE cost if no subcon

        # Format for display (rounding to 2 decimal places if values exist)
        role_str = str(role)
        fte_hours_str = f"{fte_hours:.2f}" if fte_hours is not None else "TBD"
        fte_cost_str = f"{fte_cost:.2f}" if fte_cost is not None else "TBD"
        subcon_hours_str = f"{subcon_hours:.2f}" if subcon_hours is not None else "TBD"
        subcon_cost_str = f"{subcon_cost:.2f}" if subcon_cost is not None else "TBD"
        total_hours_str = f"{total_hours:.2f}" if total_hours is not None else "TBD"
        total_cost_str = f"{total_cost:.2f}" if total_cost is not None else "TBD"

        rows.append(f"| {role_str} | {fte_hours_str} | {fte_cost_str} | {subcon_hours_str} | {subcon_cost_str} | {total_hours_str} | {total_cost_str} |")
        serial += 1

    if not rows:
        return "_No data available for Detailed Breakdown by Role._"

    # Table header
    table_md = """| Role | FTE Hours | FTE Cost | Subcon Hours | Subcon Cost | Total Hours | Total Cost |
|----|---------|--------|------------|-----------|-----------|----------|"""
    table_md += "\n" + "\n".join(rows)
    return table_md


def get_html_summary(project_title, summary, request_id, project_id, company_id):
    html_summary = ""
    # Import here to avoid circular imports
    from src.db.connect_db import connect_with_sql, fetch_df
    sql_db_status, sql_db_engine = connect_with_sql()
    try:
        debug_log("function started", "get_html_summary", request_id)

        # Check if project_title is None or empty
        if not project_title:
            debug_log("Project title is None or empty, using default title", "get_html_summary", request_id)
            project_title = "Project Summary"

        # Check if project_id or company_id are None or empty
        if not project_id or not company_id:
            debug_log(f"Project ID ({project_id}) or Company ID ({company_id}) is None or empty", "get_html_summary", request_id)
            # We'll continue with the function, but the database queries might fail

        # Step 1: Query project metadata from DB
        project_status = False
        project_df = None

        if project_id and company_id and sql_db_status:
            try:
                debug_log(f"querying certaintimaster.projects for project {str(project_id)} project of company {str(company_id)}.", "get_html_summary", request_id)
                query = f"SELECT * FROM certaintimaster.projects WHERE projectId = '{project_id}' AND companyId = '{company_id}'"
                start_time = time.time()
                project_status, project_df = fetch_df(query, sql_db_engine)
                debug_log(f"sql fetch time taken: {str(time.time() - start_time)}", "get_html_summary", request_id)

                if not project_status or project_df is None or project_df.empty:
                    debug_log(f"No project data found for project {str(project_id)} of company {str(company_id)}", "get_html_summary", request_id)
            except Exception as db_error:
                error_log(400, f"Database query failed: {str(db_error)}", "get_html_summary", request_id)

        # Check if summary is None or empty
        if not summary:
            debug_log("Summary is None or empty, using default empty values", "get_html_summary", request_id)
            summary = {}

        template_sections = {
            "Project Details": {"summary": "","summary_tag_ids": 1},
            "Project Overview": summary.get("Project Overview", {"summary": "", "summary_tag_ids": 2}),
            "Business Challenges": summary.get("Business Challenges", {"summary": "", "summary_tag_ids": 3}),
            "Solution Implementation": {"summary": "", "summary_tag_ids": 4},
            "Technology Stack": summary.get("Technology", {"summary": "", "summary_tag_ids": 5}),
            "Modular Approach": summary.get("Approach", {"summary": "", "summary_tag_ids": 6}),
            "Business Impact": summary.get("Business Impact", {"summary": "", "summary_tag_ids": 7}),
            "R&D Involvement Score": summary.get("Research & Development (R&D) Involvement",{"summary": "", "summary_tag_ids": 8}),
            "Effort Breakdown by Role": {"summary": "", "summary_tag_ids": 9},
            "Grouped Role-Level Effort Breakdown": {"summary": "TBD", "summary_tag_ids": 10},
            "Detailed Breakdown by Role": {"summary": "To be populated from DB", "summary_tag_ids": 11},
            "Key Takeaways": summary.get("Key Takeaways", {"summary": "", "summary_tag_ids": 12}),
            "Conclusion": summary.get("Conclusion", {"summary": "", "summary_tag_ids": 13}),
        }

        status = False
        teammembers_df = None

        if project_id and company_id and sql_db_status:
            try:
                query = f"""SELECT projectRole, totalHours, hourlyrate, totalcost, s_total_cost FROM certaintimaster.teammembers WHERE projectId = '{project_id}' AND companyId = '{company_id}'"""
                start_time = time.time()
                status, teammembers_df = fetch_df(query, sql_db_engine)
                debug_log(f"teammembers sql fetch time taken: {str(time.time() - start_time)}", "get_html_summary", request_id)

                if not status or teammembers_df is None:
                    debug_log(f"No teammembers data found for project {str(project_id)} of company {str(company_id)}", "get_html_summary", request_id)
            except Exception as db_error:
                error_log(400, f"Teammembers database query failed: {str(db_error)}", "get_html_summary", request_id)

        if status and not teammembers_df.empty:
            detailed_md = generate_detailed_breakdown_table(teammembers_df)
            template_sections["Detailed Breakdown by Role"]["summary"] = detailed_md
        else:
            template_sections["Detailed Breakdown by Role"][
                "summary"] = "_No data available for Detailed Breakdown by Role._"

        # Step 2: Build the markdown for Project Details
        if project_status and not project_df.empty:
            row = project_df.iloc[0]
            # Try different field names for each piece of information
            # For customer name, try multiple possible field names
            customer_name = row.get('projectportfolio', row.get('customer_name', row.get('customername', 'N/A')))
            customer_group = row.get('notes', row.get('customer_group', row.get('customergroup', 'N/A')))
            project_code = row.get('projectcode', row.get('project_code', 'N/A'))
            contract_type = row.get('projecttype', row.get('contract_type', row.get('contracttype', 'N/A')))

            # For financial data, try multiple possible field names
            fte_cost = row.get('s_fte_cost', row.get('fte_cost', row.get('ftecost', 'N/A')))
            subcon_cost = row.get('s_subcon_cost', row.get('subcon_cost', row.get('subconcost', 'N/A')))
            total_cost = row.get('s_total_project_cost', row.get('total_project_cost', row.get('totalprojectcost', 'N/A')))

            project_details_md = textwrap.dedent(f"""
                **Customer Name:** {customer_name}  
                **Customer Group:** {customer_group}  
                **Project Code:** {project_code}  
                **Contract Type:** {contract_type}  

                <p style="font-size: 18px; font-weight: bold; margin-top: 10px;">Financial Breakdown</p>

                | Cost Type     | Total Cost (Currency) |
                |---------------|------------------------|
                | FTE Cost      | {fte_cost} |
                | SubCon Cost   | {subcon_cost} |
                | Total Cost    | {total_cost} |
            """).strip()

            template_sections["Project Details"]["summary"] = project_details_md


        # Normalize tag IDs in both summary and template_sections
        for section in template_sections.values():
            try:
                section["summary_tag_ids"] = int(section.get("summary_tag_ids",99))
            except (ValueError, TypeError):
                section["summary_tag_ids"] = 99

        # Step 4: Sort by tag ID
        sorted_data = template_sections

        icon_map = {
            "Project Details": "🗂️",
            "Project Overview": "📊",
            "Business Challenges": "⚠️",
            "Solution Implementation": "🧩",
            "Technology Stack": "🛠️",
            "Modular Approach": "💡",
            "Business Impact": "📈",
            "R&D Involvement Score": "🧠",
            "Effort Breakdown by Role": "📋",
            "Grouped Role-Level Effort Breakdown": "🧑‍🔬",
            "Detailed Breakdown by Role": "👥",
            "Key Takeaways": "🎯",
            "Conclusion": "🏁"
        }

        # Step 5: Render HTML
        html_summary = f"""
        <div style="font-family: 'Segoe UI', sans-serif; background-color: #FAFAFA; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
            <style>
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #CCC; padding: 8px; text-align: left; }}
            </style>
            <h1 style="color: #4D648D;">{project_title} - Technical Summary</h1>
        """

        for summary_tag, summary_content in sorted_data.items():
            # Check if summary_content has a 'summary' key
            if 'summary' not in summary_content or not summary_content['summary']:
                debug_log(f"Summary content for {summary_tag} is missing or empty, using default empty value", "get_html_summary", request_id)
                summary_content['summary'] = ""

            # Step 1: Remove excess newlines
            cleaned_text = re.sub(r'\n{2,}', '\n', summary_content['summary'])  # collapse extra newlines
            cleaned_text = re.sub(r'^(?:\s*)[*+•]\s+', '- ', cleaned_text, flags=re.MULTILINE)  # normalize bullets

            markdown_summary = markdown.markdown(
                cleaned_text,
                extensions=['markdown.extensions.extra', 'markdown.extensions.tables', 'markdown.extensions.sane_lists']
            )

            icon = icon_map.get(summary_tag.strip(), "📝")

            # Define which tags should be <h3>
            h3_tags = {
                "Technology Stack",
                "Modular Approach",
                "Business Impact",
                "Grouped Role-Level Effort Breakdown",
                "Detailed Breakdown by Role"
            }

            # Choose heading level
            if summary_tag in h3_tags:
                header_html = f'<h3 style="color: #00A398; margin-bottom: 8px;">{icon} {summary_tag}</h3>'
            else:
                header_html = f'<h2 style="color: #00A398; margin-bottom: 8px;">{icon} {summary_tag}</h2>'

            html_summary += f"""
                <div style="margin-bottom: 20px; padding-left: 10px;">
                    {header_html}
                    <div style="padding-left: 20px; line-height: 1.6; margin-top: 12px;">{markdown_summary}</div>
                </div>
                """

        html_summary += "</div>"
        debug_log(f"HTML summary generated successfully, length: {len(html_summary)}", "get_html_summary", request_id)

        # If html_summary is empty or very short, it might indicate a problem
        if len(html_summary) < 100:
            debug_log(f"WARNING: Generated HTML summary is very short ({len(html_summary)} characters)", "get_html_summary", request_id)

        return html_summary

    except Exception as e:
        error_log(400, f"Exception occurred in get_html_summary: {str(e)}", "get_html_summary", request_id)

        # Add more detailed error logging
        import traceback
        error_log(400, f"Traceback: {traceback.format_exc()}", "get_html_summary", request_id)

        # Log the parameters that were passed to the function
        error_log(400, f"project_title: {project_title}", "get_html_summary", request_id)
        error_log(400, f"summary keys: {list(summary.keys()) if summary else 'None'}", "get_html_summary", request_id)
        error_log(400, f"request_id: {request_id}", "get_html_summary", request_id)
        error_log(400, f"project_id: {project_id}", "get_html_summary", request_id)
        error_log(400, f"company_id: {company_id}", "get_html_summary", request_id)

        # Generate a default HTML summary to ensure the field is never empty
        default_html_summary = f"""
        <div style="font-family: 'Segoe UI', sans-serif; background-color: #FAFAFA; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
            <h1 style="color: #4D648D;">{project_title} - Technical Summary</h1>
            <p>An error occurred while generating the summary. Please try again later.</p>
            <p>Error details: {str(e)}</p>
        </div>
        """

        debug_log("Generated default HTML summary due to exception", "get_html_summary", request_id)
        return default_html_summary

def fetch_ai_configuration(param_key: str, cast_type: str = "string", default=None):
    """
    Fetch a parameter value from the env_configurations table using shared engine.

    :param param_key: Name of the environment key to fetch.
    :param cast_type: 'string' | 'int' | 'float' | 'bool'
    :param default: Value to return if key not found or cast fails.
    :return: Value cast to appropriate type or `default`.
    """
    try:
        # Import here to avoid circular imports
        from src.db.connect_db import connect_with_sql
        sql_db_status, sql_db_engine = connect_with_sql()

        with sql_db_engine.connect() as conn:
            result = conn.execute(
                text("SELECT param_value FROM master_ai_configurations WHERE param_key = :param_key LIMIT 1"),
                {"param_key": param_key}
            ).fetchone()

        if not result or result[0] is None:
            debug_log(f"{param_key} not found in env_configurations", "fetch_env_value", "N/A", path="logs")
            return default

        raw_value = result[0]

        # Apply casting
        if cast_type == "int":
            return int(raw_value)
        elif cast_type == "float":
            return float(raw_value)
        elif cast_type == "bool":
            return raw_value.lower() in ["true", "1", "yes"]
        else:
            return str(raw_value)

    except Exception as e:
        error_log(500, f"Error fetching {param_key} from DB: {str(e)}", "fetch_env_value", "N/A", path="logs")
        return default


def convert_html_to_markdown(html_content: str) -> str:
    """
    Convert HTML content to Markdown format for easier processing by LLMs.

    Args:
        html_content: HTML string to convert

    Returns:
        Markdown formatted string
    """
    # Clean up and parse the HTML
    soup = BeautifulSoup(html_content, "html.parser")

    # Remove style attributes to reduce noise
    for tag in soup():
        if 'style' in tag.attrs:
            del tag.attrs['style']

    # Convert cleaned HTML to markdown
    markdown = html2text.html2text(str(soup))

    # Optional: remove excessive blank lines
    lines = [line.strip() for line in markdown.splitlines()]
    cleaned_md = '\n'.join([line for line in lines if line])

    return cleaned_md


# from src.logging.config_log import debug_log,error_log
# import markdown
# import re
# def get_html_summary(project_title,summary,request_id):
#     html_summary = ""
#     try:
#         debug_log(f"function started","get_html_summary",request_id)
#         html_summary = f"<h2>{project_title}</h2>\n"
#
#         # Sort the dictionary by 'intent_sl_no'
#         sorted_data = dict(sorted(summary.items(), key=lambda item: item[1]["summary_tag_ids"]))
#
#         for summary_tag,summary_content in sorted_data.items():
#             cleaned_text = re.sub(r'\n{2,}', '\n', summary_content['summary'])
#             markdown_summary = markdown.markdown(cleaned_text)
#             html_summary += f"<h3>{summary_tag}</h3>\n<div style='padding-left: 20px'>{markdown_summary}</div>\n"
#         return html_summary
#     except Exception as e:
#         error_log(400,f"exception occurred: {str(e)}","get_html_summary",request_id)
#         return html_summary


#-----------------------------------------------------------------------------------------------------------------------
# # Sample HTML output

# Project Title
# 1. Project Details:
## Customer Name:
## Customer Group:
## Project Code:
## Contract Type:
## 1.1. Financial Breakdown
# |Cost Type    | Total Cost (Currency) |
# |-------------|-----------------------|
# | FTE Cost    | Cost value from table |
# |-------------|-----------------------|
# | SubCon Cost | Cost value from table |
# |-------------|-----------------------|
# | Total Cost  | Sum of cost           |
# |-------------|-----------------------|
# 2. Project Overview
# 3. Business Challenges
# 4. Solution Implementation
## 4.1 Technology Stack
## 4.2 Modular Approach
## 4.3 Business Impact

# 5. Research & Development (R&D) Involvement Score

# 6. Effort Breakdown by Role

## 7.1 Grouped Role-Level Effort Breakdown
## 7.2 Detailed Breakdown by Role
# |Role|FTE Hours|FTE Cost|Subcon Hours|Subcon Cost|Total Hours|Total Cost|
# |----|---------|--------|------------|-----------|-----------|----------|
# |TBD |TBD      |TBD     |TBD         |TBD        |TBD        |TBD       |
# |---|---------|--------|------------|-----------|-----------|----------|

# 8. Key Takeaways

# 9. Conclusion
