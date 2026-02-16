import pandas as pd
import numpy as np
from typing import Dict, Any, List
import json
from datetime import datetime
from agents.base_agent import BaseAgent
import logging

logger = logging.getLogger(__name__)


class DataEngineerAgent(BaseAgent):
    """Agent responsible for data profiling and quality assessment using DAMA UK dimensions."""
    
    def __init__(self, project_id: str):
        """
        Initialize the Data Engineer agent.
        
        Args:
            project_id: Unique identifier for the project
        """
        super().__init__(project_id, "DataEngineer")
        
        # Common validity patterns
        self.validity_patterns = {
            'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
            'phone': r'^[\d\s\-\+\(\)]{7,20}$',
            'date_iso': r'^\d{4}-\d{2}-\d{2}$',
            'url': r'^https?://[^\s]+$',
            'postal_code_uk': r'^[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}$',
            'postal_code_us': r'^\d{5}(-\d{4})?$',
        }
    
    def execute(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Profile uploaded dataset with comprehensive quality assessment.
        
        Args:
            context: Must contain 'data_path' key with path to CSV file
            
        Returns:
            Dict with profiling results including:
            - status: 'success' or 'error'
            - profile: Statistical profile of the data
            - quality_assessment: DAMA UK quality dimensions assessment
            - ai_analysis: Claude's analysis and recommendations
            - cost: API cost incurred
        """
        self.start()
        
        data_path = context.get('data_path')
        if not data_path:
            raise ValueError("data_path not provided in context")
        
        # Load data
        logger.info("Loading data from %s", data_path)
        df = pd.read_csv(data_path)
        
        # Basic profiling
        profile = self._profile_data(df)
        
        # DAMA UK Quality Assessment
        quality_assessment = self._assess_data_quality(df)
        
        # Get AI analysis
        ai_analysis = self._analyze_with_claude(profile, quality_assessment)
        
        # Combine results
        result = {
            "status": "success",
            "profile": profile,
            "quality_assessment": quality_assessment,
            "ai_analysis": ai_analysis,
            "cost": self.cost
        }
        
        self.complete()
        return result
    
    def _profile_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate statistical profile of dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with profiling statistics
        """
        profile = {
            "basic_info": {
                "rows": len(df),
                "columns": len(df.columns),
                "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2)
            },
            "columns": {},
            "missing_values": {},
            "duplicates": int(df.duplicated().sum()),
            "numeric_summary": {}
        }
        
        # Per-column analysis
        for col in df.columns:
            col_data = df[col]
            
            profile["columns"][col] = {
                "dtype": str(col_data.dtype),
                "unique_values": int(col_data.nunique()),
                "missing_count": int(col_data.isna().sum()),
                "missing_percentage": round(float(col_data.isna().mean() * 100), 2)
            }
            
            # Numeric columns - add statistical summary
            if pd.api.types.is_numeric_dtype(col_data):
                profile["numeric_summary"][col] = {
                    "mean": round(float(col_data.mean()), 4) if not col_data.isna().all() else None,
                    "std": round(float(col_data.std()), 4) if not col_data.isna().all() else None,
                    "min": float(col_data.min()) if not col_data.isna().all() else None,
                    "max": float(col_data.max()) if not col_data.isna().all() else None,
                    "median": float(col_data.median()) if not col_data.isna().all() else None
                }
        
        # Overall missing values
        profile["missing_values"] = {
            "total_missing": int(df.isna().sum().sum()),
            "percentage": round(float(df.isna().mean().mean() * 100), 2)
        }
        
        return profile
    
    def _assess_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess data quality across DAMA UK's six dimensions.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with quality scores and details for each dimension
        """
        quality = {
            "overall_score": 0.0,
            "dimensions": {
                "completeness": self._assess_completeness(df),
                "uniqueness": self._assess_uniqueness(df),
                "consistency": self._assess_consistency(df),
                "timeliness": self._assess_timeliness(df),
                "validity": self._assess_validity(df),
                "accuracy": self._assess_accuracy(df)
            }
        }
        
        # Calculate overall score (weighted average)
        weights = {
            "completeness": 0.20,
            "uniqueness": 0.15,
            "consistency": 0.20,
            "timeliness": 0.10,
            "validity": 0.20,
            "accuracy": 0.15
        }
        
        total_score = sum(
            quality["dimensions"][dim]["score"] * weights[dim]
            for dim in weights
        )
        quality["overall_score"] = round(total_score, 2)
        
        return quality
    
    def _assess_completeness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess completeness: degree to which records and values are present.
        """
        total_cells = df.size
        filled_cells = total_cells - df.isna().sum().sum()
        overall_completeness = (filled_cells / total_cells) * 100 if total_cells > 0 else 0
        
        # Per-column completeness
        column_completeness = {}
        for col in df.columns:
            filled = df[col].notna().sum()
            total = len(df)
            pct = (filled / total) * 100 if total > 0 else 0
            column_completeness[col] = {
                "filled_count": int(filled),
                "total_count": int(total),
                "completeness_pct": round(pct, 2)
            }
        
        # Identify columns with low completeness (<90%)
        low_completeness_cols = [
            col for col, data in column_completeness.items()
            if data["completeness_pct"] < 90
        ]
        
        return {
            "score": round(overall_completeness, 2),
            "description": "Degree to which records are present and values are populated",
            "details": {
                "total_cells": int(total_cells),
                "filled_cells": int(filled_cells),
                "missing_cells": int(total_cells - filled_cells),
                "column_completeness": column_completeness,
                "low_completeness_columns": low_completeness_cols
            },
            "issues": len(low_completeness_cols),
            "severity": "high" if overall_completeness < 80 else "medium" if overall_completeness < 95 else "low"
        }
    
    def _assess_uniqueness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess uniqueness: degree to which there is no duplication in records.
        """
        total_rows = len(df)
        duplicate_rows = df.duplicated().sum()
        unique_rows = total_rows - duplicate_rows
        uniqueness_pct = (unique_rows / total_rows) * 100 if total_rows > 0 else 100
        
        # Per-column uniqueness analysis
        column_uniqueness = {}
        potential_key_columns = []
        
        for col in df.columns:
            unique_count = df[col].nunique()
            total_count = df[col].notna().sum()
            uniqueness = (unique_count / total_count) * 100 if total_count > 0 else 0
            
            column_uniqueness[col] = {
                "unique_values": int(unique_count),
                "total_values": int(total_count),
                "uniqueness_pct": round(uniqueness, 2),
                "is_potential_key": uniqueness == 100 and total_count == total_rows
            }
            
            if column_uniqueness[col]["is_potential_key"]:
                potential_key_columns.append(col)
        
        # Find duplicate records
        duplicate_indices = df[df.duplicated(keep=False)].index.tolist()[:10]  # First 10
        
        return {
            "score": round(uniqueness_pct, 2),
            "description": "Degree to which there is no duplication in records",
            "details": {
                "total_rows": int(total_rows),
                "unique_rows": int(unique_rows),
                "duplicate_rows": int(duplicate_rows),
                "column_uniqueness": column_uniqueness,
                "potential_key_columns": potential_key_columns,
                "sample_duplicate_indices": duplicate_indices
            },
            "issues": int(duplicate_rows),
            "severity": "high" if uniqueness_pct < 95 else "medium" if uniqueness_pct < 99 else "low"
        }
    
    def _assess_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess consistency: degree to which values don't contradict each other.
        """
        issues = []
        checks_performed = 0
        checks_passed = 0
        
        # Check 1: Date consistency (start dates before end dates)
        date_cols = self._detect_date_columns(df)
        date_pairs = self._find_date_pairs(date_cols)
        
        for start_col, end_col in date_pairs:
            checks_performed += 1
            try:
                start_dates = pd.to_datetime(df[start_col], errors='coerce')
                end_dates = pd.to_datetime(df[end_col], errors='coerce')
                invalid_mask = (start_dates > end_dates) & start_dates.notna() & end_dates.notna()
                invalid_count = invalid_mask.sum()
                
                if invalid_count == 0:
                    checks_passed += 1
                else:
                    issues.append({
                        "type": "date_order",
                        "description": f"{start_col} > {end_col} in {invalid_count} records",
                        "affected_rows": int(invalid_count),
                        "columns": [start_col, end_col]
                    })
            except Exception:
                pass
        
        # Check 2: Numeric range consistency
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            checks_performed += 1
            # Check for negative values in columns that shouldn't have them
            if any(keyword in col.lower() for keyword in ['age', 'count', 'quantity', 'amount', 'price']):
                negative_count = (df[col] < 0).sum()
                if negative_count == 0:
                    checks_passed += 1
                else:
                    issues.append({
                        "type": "negative_value",
                        "description": f"Unexpected negative values in {col}",
                        "affected_rows": int(negative_count),
                        "columns": [col]
                    })
        
        # Check 3: Categorical consistency (case sensitivity)
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            checks_performed += 1
            if df[col].notna().any():
                unique_values = df[col].dropna().unique()
                lower_unique = set(str(v).lower() for v in unique_values)
                if len(unique_values) != len(lower_unique):
                    checks_passed += 0.5  # Partial pass
                    issues.append({
                        "type": "case_inconsistency",
                        "description": f"Case inconsistencies in {col}",
                        "affected_rows": None,
                        "columns": [col]
                    })
                else:
                    checks_passed += 1
        
        consistency_score = (checks_passed / checks_performed * 100) if checks_performed > 0 else 100
        
        return {
            "score": round(consistency_score, 2),
            "description": "Degree to which values do not contradict other values",
            "details": {
                "checks_performed": int(checks_performed),
                "checks_passed": int(checks_passed),
                "date_columns_found": date_cols,
                "date_pairs_checked": date_pairs,
                "issues_found": issues
            },
            "issues": len(issues),
            "severity": "high" if consistency_score < 90 else "medium" if consistency_score < 98 else "low"
        }
    
    def _assess_timeliness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess timeliness: degree to which data is up-to-date.
        Note: Limited assessment without metadata about when data was collected.
        """
        date_cols = self._detect_date_columns(df)
        timeliness_info = {}
        stale_columns = []
        
        current_date = datetime.now()
        
        for col in date_cols:
            try:
                dates = pd.to_datetime(df[col], errors='coerce')
                valid_dates = dates.dropna()
                
                if len(valid_dates) > 0:
                    max_date = valid_dates.max()
                    min_date = valid_dates.min()
                    days_since_latest = (current_date - max_date.to_pydatetime()).days
                    
                    timeliness_info[col] = {
                        "earliest_date": str(min_date.date()),
                        "latest_date": str(max_date.date()),
                        "days_since_latest": int(days_since_latest),
                        "is_stale": days_since_latest > 365  # Consider stale if > 1 year old
                    }
                    
                    if timeliness_info[col]["is_stale"]:
                        stale_columns.append(col)
            except Exception:
                pass
        
        # Calculate score based on staleness
        if not date_cols:
            timeliness_score = 100  # No date columns to assess
        elif not stale_columns:
            timeliness_score = 100
        else:
            timeliness_score = ((len(date_cols) - len(stale_columns)) / len(date_cols)) * 100
        
        return {
            "score": round(timeliness_score, 2),
            "description": "Degree to which data reflects current state and is up-to-date",
            "details": {
                "date_columns_analyzed": date_cols,
                "column_timeliness": timeliness_info,
                "stale_columns": stale_columns,
                "assessment_date": str(current_date.date())
            },
            "issues": len(stale_columns),
            "severity": "high" if timeliness_score < 50 else "medium" if timeliness_score < 80 else "low",
            "note": "Limited assessment - requires metadata about data collection timing for full evaluation"
        }
    
    def _assess_validity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess validity: degree to which data is in expected range and format.
        """
        validity_checks = {}
        total_checks = 0
        passed_checks = 0
        invalid_columns = []
        
        for col in df.columns:
            col_lower = col.lower()
            col_data = df[col].dropna()
            
            if len(col_data) == 0:
                continue
            
            checks = []
            
            # Check for email format
            if any(keyword in col_lower for keyword in ['email', 'e-mail', 'mail']):
                total_checks += 1
                valid_count = col_data.astype(str).str.match(self.validity_patterns['email']).sum()
                validity_pct = (valid_count / len(col_data)) * 100
                checks.append({
                    "check": "email_format",
                    "valid_count": int(valid_count),
                    "total_count": int(len(col_data)),
                    "validity_pct": round(validity_pct, 2)
                })
                if validity_pct >= 95:
                    passed_checks += 1
                else:
                    invalid_columns.append(col)
            
            # Check for phone format
            elif any(keyword in col_lower for keyword in ['phone', 'tel', 'mobile', 'cell']):
                total_checks += 1
                valid_count = col_data.astype(str).str.match(self.validity_patterns['phone']).sum()
                validity_pct = (valid_count / len(col_data)) * 100
                checks.append({
                    "check": "phone_format",
                    "valid_count": int(valid_count),
                    "total_count": int(len(col_data)),
                    "validity_pct": round(validity_pct, 2)
                })
                if validity_pct >= 95:
                    passed_checks += 1
                else:
                    invalid_columns.append(col)
            
            # Check for date format
            elif any(keyword in col_lower for keyword in ['date', 'time', 'dob', 'birth']):
                total_checks += 1
                try:
                    parsed = pd.to_datetime(col_data, errors='coerce')
                    valid_count = parsed.notna().sum()
                    validity_pct = (valid_count / len(col_data)) * 100
                    checks.append({
                        "check": "date_format",
                        "valid_count": int(valid_count),
                        "total_count": int(len(col_data)),
                        "validity_pct": round(validity_pct, 2)
                    })
                    if validity_pct >= 95:
                        passed_checks += 1
                    else:
                        invalid_columns.append(col)
                except Exception:
                    invalid_columns.append(col)
            
            # Check for age validity (0-120)
            elif any(keyword in col_lower for keyword in ['age']):
                total_checks += 1
                if pd.api.types.is_numeric_dtype(col_data):
                    valid_count = ((col_data >= 0) & (col_data <= 120)).sum()
                    validity_pct = (valid_count / len(col_data)) * 100
                    checks.append({
                        "check": "age_range",
                        "valid_count": int(valid_count),
                        "total_count": int(len(col_data)),
                        "validity_pct": round(validity_pct, 2),
                        "expected_range": "0-120"
                    })
                    if validity_pct >= 95:
                        passed_checks += 1
                    else:
                        invalid_columns.append(col)
            
            # Check numeric columns for outliers
            elif pd.api.types.is_numeric_dtype(df[col]):
                total_checks += 1
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((col_data < Q1 - 3*IQR) | (col_data > Q3 + 3*IQR)).sum()
                outlier_pct = (outliers / len(col_data)) * 100
                validity_pct = 100 - outlier_pct
                checks.append({
                    "check": "outlier_detection",
                    "outlier_count": int(outliers),
                    "total_count": int(len(col_data)),
                    "validity_pct": round(validity_pct, 2)
                })
                if validity_pct >= 95:
                    passed_checks += 1
                else:
                    invalid_columns.append(col)
            
            if checks:
                validity_checks[col] = checks
        
        validity_score = (passed_checks / total_checks * 100) if total_checks > 0 else 100
        
        return {
            "score": round(validity_score, 2),
            "description": "Degree to which data is in expected range and format",
            "details": {
                "checks_performed": int(total_checks),
                "checks_passed": int(passed_checks),
                "column_validity": validity_checks,
                "invalid_columns": list(set(invalid_columns))
            },
            "issues": len(set(invalid_columns)),
            "severity": "high" if validity_score < 80 else "medium" if validity_score < 95 else "low"
        }
    
    def _assess_accuracy(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess accuracy: degree to which data matches reality.
        Note: True accuracy requires ground truth data for comparison.
        This provides proxy measures and flags potential accuracy issues.
        """
        accuracy_indicators = []
        potential_issues = []
        
        # Check 1: Impossible values
        for col in df.columns:
            col_lower = col.lower()
            col_data = df[col].dropna()
            
            if len(col_data) == 0:
                continue
            
            # Future dates for DOB
            if any(keyword in col_lower for keyword in ['dob', 'birth', 'born']):
                try:
                    dates = pd.to_datetime(col_data, errors='coerce')
                    future_dates = (dates > datetime.now()).sum()
                    if future_dates > 0:
                        potential_issues.append({
                            "type": "impossible_value",
                            "column": col,
                            "description": f"{future_dates} future birth dates detected",
                            "severity": "high"
                        })
                except Exception:
                    pass
            
            # Percentage values outside 0-100
            if any(keyword in col_lower for keyword in ['percent', 'pct', 'rate', '%']):
                if pd.api.types.is_numeric_dtype(col_data):
                    invalid = ((col_data < 0) | (col_data > 100)).sum()
                    if invalid > 0:
                        potential_issues.append({
                            "type": "out_of_range",
                            "column": col,
                            "description": f"{invalid} values outside 0-100% range",
                            "severity": "medium"
                        })
        
        # Check 2: Statistical anomalies
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            col_data = df[col].dropna()
            if len(col_data) > 10:
                mean = col_data.mean()
                std = col_data.std()
                if std > 0:
                    z_scores = np.abs((col_data - mean) / std)
                    extreme_outliers = (z_scores > 4).sum()
                    if extreme_outliers > 0:
                        accuracy_indicators.append({
                            "column": col,
                            "indicator": "extreme_outliers",
                            "count": int(extreme_outliers),
                            "note": "May indicate data entry errors"
                        })
        
        # Calculate score (proxy based on issues found)
        issue_penalty = len(potential_issues) * 5 + len(accuracy_indicators) * 2
        accuracy_score = max(0, 100 - issue_penalty)
        
        return {
            "score": round(accuracy_score, 2),
            "description": "Degree to which data matches reality (proxy assessment)",
            "details": {
                "potential_issues": potential_issues,
                "statistical_anomalies": accuracy_indicators,
                "columns_analyzed": int(len(df.columns))
            },
            "issues": len(potential_issues),
            "severity": "high" if accuracy_score < 70 else "medium" if accuracy_score < 90 else "low",
            "note": "True accuracy assessment requires ground truth data for comparison"
        }
    
    def _detect_date_columns(self, df: pd.DataFrame) -> List[str]:
        """Detect columns that likely contain dates."""
        date_cols = []
        date_keywords = ['date', 'time', 'day', 'month', 'year', 'dob', 'birth', 
                         'created', 'updated', 'modified', 'start', 'end', 'from', 'to']
        
        for col in df.columns:
            col_lower = col.lower()
            # Check by name
            if any(keyword in col_lower for keyword in date_keywords):
                date_cols.append(col)
            # Check by dtype
            elif df[col].dtype == 'datetime64[ns]':
                date_cols.append(col)
            # Try to parse as date
            elif df[col].dtype == 'object':
                try:
                    sample = df[col].dropna().head(100)
                    if len(sample) > 0:
                        parsed = pd.to_datetime(sample, errors='coerce')
                        if parsed.notna().mean() > 0.8:
                            date_cols.append(col)
                except Exception:
                    pass
        
        return list(set(date_cols))
    
    def _find_date_pairs(self, date_cols: List[str]) -> List[tuple]:
        """Find pairs of start/end date columns."""
        pairs = []
        start_keywords = ['start', 'begin', 'from', 'created', 'open']
        end_keywords = ['end', 'finish', 'to', 'close', 'completed', 'updated']
        
        for col in date_cols:
            col_lower = col.lower()
            for start_kw in start_keywords:
                if start_kw in col_lower:
                    # Look for matching end column
                    for end_kw in end_keywords:
                        potential_end = col_lower.replace(start_kw, end_kw)
                        for other_col in date_cols:
                            if other_col.lower() == potential_end:
                                pairs.append((col, other_col))
        
        return pairs
    
    def _analyze_with_claude(self, profile: Dict[str, Any], 
                             quality_assessment: Dict[str, Any]) -> str:
        """
        Use Claude to analyze data quality and suggest actions.
        
        Args:
            profile: Data profile dictionary
            quality_assessment: Quality assessment dictionary
            
        Returns:
            Claude's analysis and recommendations as string
        """
        system_prompt = """You are a data quality expert using the DAMA UK data quality framework. 
Analyze the provided dataset profile and quality assessment across the six dimensions:
1. Completeness - Are all required records and values present?
2. Uniqueness - Is there duplication that needs addressing?
3. Consistency - Are there contradictions in the data?
4. Timeliness - Is the data current enough for its intended use?
5. Validity - Is data in expected formats and ranges?
6. Accuracy - Does the data appear to reflect reality?

Provide:
1. Executive summary of overall data quality
2. Critical issues requiring immediate attention
3. Specific remediation recommendations for each dimension with issues
4. Trade-off considerations between dimensions

Be concise, specific, and actionable."""

        # Prepare summary for Claude
        summary = {
            "dataset_overview": {
                "rows": profile["basic_info"]["rows"],
                "columns": profile["basic_info"]["columns"]
            },
            "overall_quality_score": quality_assessment["overall_score"],
            "dimension_scores": {
                dim: data["score"] 
                for dim, data in quality_assessment["dimensions"].items()
            },
            "critical_issues": {
                dim: {
                    "score": data["score"],
                    "issues": data["issues"],
                    "severity": data["severity"]
                }
                for dim, data in quality_assessment["dimensions"].items()
                if data["severity"] == "high"
            }
        }

        user_message = f"""Analyze this dataset's quality assessment:

{json.dumps(summary, indent=2)}

Provide a concise analysis with prioritized recommendations."""

        response = self._call_claude(
            messages=[{"role": "user", "content": user_message}],
            system=system_prompt,
            max_tokens=2000
        )
        
        return response["content"]
