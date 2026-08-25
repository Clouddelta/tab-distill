"""
Batch script to run tabarena_single_mulindex.py for multiple task IDs

Usage:
    # Run all 30 TabArena binary tasks with TabPFN v2.6 and FBII
    python tabarena_batch_tasks_mulindex.py --tabpfn-version v2.6 --indices fbii

    # Process specific task IDs (positional arguments)
    python tabarena_batch_tasks_mulindex.py 363621 363629 --indices fbii

    # Small GPU smoke test in a custom output directory
    python tabarena_batch_tasks_mulindex.py 363621 --num-samples 1 --indices fbii --output-dir my_results
"""
import traceback
import time
import argparse
from pathlib import Path

# Import the single-task implementation and its shared CLI choices.
from tabarena_single_mulindex import (
    INTERACTION_INDEX_CHOICES,
    TABPFN_VERSION_CHOICES,
    normalize_index_types,
    process_task,
)

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'tabarena_result'

# All binary-classification tasks in the official TabArena-v0.1 metadata
# (OpenML suite 457), ordered approximately from smallest to largest dataset.
TABARENA_BINARY_TASK_IDS = (
    363621,  # blood-transfusion-service-center
    363629,  # diabetes
    363626,  # credit-g
    363696,  # qsar-biodeg
    363671,  # Fitness_Club
    363682,  # Is-this-a-good-customer
    363684,  # Marketing_Campaign
    363674,  # hazelnut-spread-contaminant-detection
    363700,  # seismic-bumps
    363620,  # Bioresponse
    363623,  # churn
    363694,  # polish_companies_bankruptcy
    363706,  # taiwanese_bankruptcy_prediction
    363689,  # NATICUSdroid
    363624,  # coil2000_insurance_policies
    363619,  # Bank_Customer_Churn
    363676,  # heloc
    363712,  # jm1
    363632,  # E-CommereShippingData
    363691,  # online_shoppers_intention
    363681,  # in_vehicle_coupon_recommendation
    363679,  # HR_Analytics_Job_Change_of_Data_Scientists
    363627,  # credit_card_clients_default
    363613,  # Amazon_employee_access
    363618,  # bank-marketing
    363683,  # kddcup09_appetency
    363630,  # Diabetes130US
    363616,  # APSFailure
    363628,  # customer_satisfaction_in_airline
    363673,  # GiveMeSomeCredit
)


def run_batch_tasks(
    task_ids,
    num_samples=0,
    output_dir=DEFAULT_OUTPUT_DIR,
    tabpfn_version="v3",
    index_types=None,
    ignore_pretraining_limits=False,
):
    """
    Run multiple tasks in sequence
    
    Args:
        task_ids: List of OpenML task IDs to process
        num_samples: Number of training samples to process per task. If 0 or None, process all.
        output_dir: Output directory for saved files
        tabpfn_version: TabPFN model generation to use (v2, v2.5, v2.6, or v3)
        index_types: Interaction index types to compute; None selects all supported indices
        ignore_pretraining_limits: Allow datasets beyond the model's official limits
    """
    index_types = normalize_index_types(index_types)
    output_dir = Path(output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (REPO_ROOT / output_dir).resolve()
    if tabpfn_version not in TABPFN_VERSION_CHOICES:
        choices = ", ".join(TABPFN_VERSION_CHOICES)
        raise ValueError(
            f"Unsupported TabPFN version {tabpfn_version!r}. Choose one of: {choices}"
        )
    version_output_dir = output_dir / f"tabpfn_{tabpfn_version.replace('.', '_')}"
    results = {}
    start_time = time.time()
    
    print(f"\n{'='*70}")
    print(f"BATCH PROCESSING: {len(task_ids)} tasks")
    print(f"TabPFN version: {tabpfn_version}")
    print(f"Interaction indices: {index_types}")
    print(f"Ignore pretraining limits: {ignore_pretraining_limits}")
    print(f"Number of samples per task: {num_samples if num_samples else 'ALL'}")
    print(f"Output directory: {version_output_dir}")
    print(f"{'='*70}\n")
    
    for idx, task_id in enumerate(task_ids, 1):
        print(f"\n{'='*70}")
        print(f"Task {idx}/{len(task_ids)}: Processing Task ID {task_id}")
        print(f"{'='*70}")
        
        task_start = time.time()
        try:
            result_data, summary_data = process_task(
                task_id=task_id,
                num_samples=num_samples,
                index_types=index_types,
                output_dir=str(output_dir),
                tabpfn_version=tabpfn_version,
                ignore_pretraining_limits=ignore_pretraining_limits,
            )
            
            task_time = time.time() - task_start
            results[task_id] = {
                'success': True,
                'time': task_time,
                'tabpfn_version': tabpfn_version,
                'index_types': index_types,
                'result': result_data,
                'summary': summary_data
            }
            print(f"\n[OK] Task {task_id} completed successfully in {task_time:.2f} seconds")
            
        except Exception as e:
            task_time = time.time() - task_start
            results[task_id] = {
                'success': False,
                'time': task_time,
                'tabpfn_version': tabpfn_version,
                'index_types': index_types,
                'error': str(e)
            }
            print(f"\n[FAILED] Task {task_id} failed after {task_time:.2f} seconds")
            print(f"Error: {e}")
            traceback.print_exc()
    
    total_time = time.time() - start_time
    
    # Print summary
    print(f"\n{'='*70}")
    print("BATCH PROCESSING SUMMARY")
    print(f"{'='*70}")
    print(f"Total tasks: {len(task_ids)}")
    successful = sum(1 for r in results.values() if r['success'])
    failed = sum(1 for r in results.values() if not r['success'])
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    
    if failed > 0:
        print(f"\nFailed tasks:")
        for task_id, result in results.items():
            if not result['success']:
                print(f"  Task {task_id}: {result.get('error', 'Unknown error')}")
    
    return results


if __name__ == "__main__":
    # Parse command line arguments using argparse
    parser = argparse.ArgumentParser(
        description='Batch process TabArena tasks with TabPFN and spectral explain',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use all 30 default binary task IDs and all training samples
  python tabarena_batch_tasks_mulindex.py
  
  # Process specific task IDs (positional arguments)
  python tabarena_batch_tasks_mulindex.py 363621 363629 --indices fbii
  
  # Process with 5 samples per task (use default task IDs)
  python tabarena_batch_tasks_mulindex.py --num-samples 5
  
  # Process specific tasks with custom settings
  python tabarena_batch_tasks_mulindex.py 363621 363629 --num-samples 2 --output-dir my_results
  
  # Process all 30 TabArena binary tasks with TabPFN v2.6 and FBII
  python tabarena_batch_tasks_mulindex.py --tabpfn-version v2.6 --indices fbii --num-samples 0
        """
    )
    
    parser.add_argument(
        'task_ids',
        type=int,
        nargs='*',  # Zero or more positional arguments
        default=None,
        help='OpenML task IDs to process. If omitted, uses all 30 TabArena binary tasks.'
    )
    
    parser.add_argument(
        '--num-samples',
        type=int,
        default=0,
        help='Number of training samples to explain per task. Use 0 for all (capped at 1000).'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help='Base output directory; results are saved in a version-specific subdirectory'
    )

    parser.add_argument(
        '--tabpfn-version',
        choices=TABPFN_VERSION_CHOICES,
        default='v3',
        help='TabPFN model generation to use (default: v3)'
    )

    parser.add_argument(
        '--indices',
        nargs='+',
        choices=INTERACTION_INDEX_CHOICES,
        default=None,
        help='Interaction indices to compute (default: all supported indices)'
    )

    parser.add_argument(
        '--ignore-pretraining-limits',
        action='store_true',
        help="Allow data beyond the selected TabPFN model's official size limits"
    )
    
    args = parser.parse_args()
    
    # Determine which task IDs to use
    # If positional task_ids are provided, use them; otherwise run all 30 binary tasks.
    task_ids = args.task_ids if args.task_ids else list(TABARENA_BINARY_TASK_IDS)
    num_samples = args.num_samples
    tabpfn_version = args.tabpfn_version
    index_types = normalize_index_types(args.indices)
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (REPO_ROOT / output_dir).resolve()
    version_output_dir = output_dir / f"tabpfn_{tabpfn_version.replace('.', '_')}"
    
    # Print configuration
    print(f"\n{'='*70}")
    print("BATCH TASK CONFIGURATION")
    print(f"{'='*70}")
    print(f"Task IDs: {task_ids}")
    print(f"TabPFN version: {tabpfn_version}")
    print(f"Interaction indices: {index_types}")
    print(f"Ignore pretraining limits: {args.ignore_pretraining_limits}")
    print(f"Number of samples per task: {num_samples} ({'ALL samples' if num_samples == 0 else f'{num_samples} sample(s)'})")
    print(f"Output directory: {version_output_dir}")
    print(f"{'='*70}\n")
    
    # Run batch processing
    results = run_batch_tasks(
        task_ids,
        num_samples=num_samples,
        output_dir=output_dir,
        tabpfn_version=tabpfn_version,
        index_types=index_types,
        ignore_pretraining_limits=args.ignore_pretraining_limits,
    )
    if any(not result['success'] for result in results.values()):
        raise SystemExit(1)

