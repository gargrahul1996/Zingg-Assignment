package zingg.common.core.executor;

import java.util.List;
import java.util.Scanner;

import org.apache.commons.logging.Log;
import org.apache.commons.logging.LogFactory;

import zingg.common.client.ILabelDataViewHelper;
import zingg.common.client.ITrainingDataModel;
import zingg.common.client.ZFrame;
import zingg.common.client.ZinggClientException;
import zingg.common.client.cols.ZidAndFieldDefSelector;
import zingg.common.client.options.ZinggOptions;
import zingg.common.client.util.ColName;
import zingg.common.client.util.DFObjectUtil;
import zingg.common.core.preprocess.IPreprocessors;
import zingg.common.core.util.LabellerUtil;

public abstract class Labeller<S,D,R,C,T> extends ZinggBase<S,D,R,C,T> implements IPreprocessors<S,D,R,C,T> {

	public static final Integer QUIT_LABELING = 9;
	public static final Integer INCREMENT = 1;
	private static final String ALLOWED_SELECTIONS_REGEX = "[0129]";
	private static final long serialVersionUID = 1L;
	protected static String name = "zingg.common.core.executor.Labeller";
	public static final Log LOG = LogFactory.getLog(Labeller.class);
	protected ITrainingDataModel<S, D, R, C> trainingDataModel;
	protected ILabelDataViewHelper<S, D, R, C> labelDataViewHelper;
	
	public Labeller() {
		setZinggOption(ZinggOptions.LABEL);
	}

    //interface-driven Design / Dependency Inversion which show class depends on abstractions(ITrainingDataModel, ILabelDataViewHelper) rather than concrete implementations.
	/**
	 *Elaborate entire labeling flow:
	 * 1) Load existing stats
	 * 2) Read unmarked record pairs
	 * 3) Preprocess pairs for display
	 * 4) Interactively collect labels via CLI
	 * 5) Post-process and write labeled output
	 */
    //follow single responsibilty principle
	public void execute() throws ZinggClientException {
		try {
			LOG.info("Reading inputs for labelling phase ...");
			getTrainingDataModel().setMarkedRecordsStat(getMarkedRecords());
			ZFrame<D,R,C>  unmarkedRecords = getUnmarkedRecords();
			ZFrame<D, R, C> preprocessedUnmarkedRecords = preprocess(unmarkedRecords);
			ZFrame<D,R,C>  updatedLabelledRecords = processRecordsCli(preprocessedUnmarkedRecords);
			postProcessAndWriteIfAny(updatedLabelledRecords, unmarkedRecords);
			LOG.info("Finished labelling phase");
		} catch (Exception e) {
			// added Use of logging and helpfulfor debugging
            //fast and Structured Error Handling
			LOG.error("Labelling phase failed", e);
			throw new ZinggClientException(e.getMessage(), e);
		}
	}

	private void postProcessAndWriteIfAny(ZFrame<D,R,C> updatedLabelledRecords, ZFrame<D,R,C> unmarkedRecords) throws ZinggClientException {
		if(updatedLabelledRecords == null){
			return;
		}
		// Create a LabellerUtil instance to reconcile newly labeled pairs with the
		// original unmarked dataset (e.g., align schema/cluster IDs, handle dedup/merge rules)
		LabellerUtil<D, R, C> labellerUtil = new LabellerUtil<D, R, C>();
		ZFrame<D, R, C> postProcessedLabelledRecords = labellerUtil.postProcessLabel(updatedLabelledRecords, unmarkedRecords);
		getTrainingDataModel().writeLabelledOutput(postProcessedLabelledRecords,args);
	}

    //print currentStatus
	private void printCurrentStats() {
		getLabelDataViewHelper().printMarkedRecordsStat(
				getTrainingDataModel().getPositivePairsCount(),
				getTrainingDataModel().getNegativePairsCount(),
				getTrainingDataModel().getNotSurePairsCount(),
				getTrainingDataModel().getTotalCount()
				);
	}

	
	/**
	 * Reads the unmarked training pairs and, if previously marked pairs exist,
	 * removes them from the unmarked set (anti-join) so we do not show duplicates.
	 * Returns null if nothing is available to label.
	 */
	public ZFrame<D,R,C> getUnmarkedRecords() {
		ZFrame<D,R,C> unmarkedRecords = null;
		ZFrame<D,R,C> markedRecords = null;
		try {
			// Load candidate pairs to be labeled from the configured unmarked pipe
			unmarkedRecords = getPipeUtil().read(false, false, getModelHelper().getTrainingDataUnmarkedPipe(args));
			try {
				// Attempt to read already-marked records; if missing, proceed without failing
				markedRecords = getPipeUtil().read(false, false, getModelHelper().getTrainingDataMarkedPipe(args));
			} catch (Exception e) {
				// This is expected on first run when no records are marked yet
				LOG.warn("No record has been marked yet");
			}			
			if (markedRecords != null ) {
				// Exclude pairs already labeled earlier using an anti-join on cluster ID
				unmarkedRecords = unmarkedRecords.join(markedRecords,ColName.CLUSTER_COLUMN, false,
						"left_anti");
				getTrainingDataModel().setMarkedRecordsStat(markedRecords);
			} 
		} catch (Exception e) {
			// Swallow hard failures into a warning; returns null to indicate no work to do
			LOG.warn("No unmarked record for labelling", e);
		}
		return unmarkedRecords;
	}

	/**
	 * Displays one pair at a time in the console, asks the user to choose
	 * whether it is a match (1), non-match (2), not sure (0), or quit (9).
	 * Accumulates updates and returns a frame of labeled records.
	 */
	public ZFrame<D,R,C> processRecordsCli(ZFrame<D,R,C>  lines) throws ZinggClientException {
		LOG.info("Processing Records for CLI Labelling");
		if (lines != null && lines.count() > 0) {
			printCurrentStats();

			// Cache lines so repeated access while iterating pairs does not re-compute
			lines = lines.cache();
//			List<C> displayCols = getLabelDataViewHelper().getDisplayColumns(lines, args);
			// Decide which columns to show based on field definitions and concise/full view
			ZidAndFieldDefSelector zidAndFieldDefSelector = new ZidAndFieldDefSelector(args.getFieldDefinition(), false, args.getShowConcise());
			//have to introduce as snowframe can not handle row.getAs with column
			//name and row and lines are out of order for the code to work properly
			//snow getAsString expects row to have same struc as dataframe which is 
			//not happening
			// Identify all cluster IDs so we can iterate pairs deterministically
			ZFrame<D,R,C> clusterIdZFrame = getLabelDataViewHelper().getClusterIdsFrame(lines);
			List<R>  clusterIDs = getLabelDataViewHelper().getClusterIds(clusterIdZFrame);
			try {
				double score;
				double prediction;
				ZFrame<D,R,C>  updatedRecords = null;
				int selectedOption = -1;
				String msg1, msg2;
				int totalPairs = clusterIDs.size();

				for (int index = 0; index < totalPairs; index++) {
					// Pull the current pair by cluster ID
					ZFrame<D,R,C>  currentPair = getLabelDataViewHelper().getCurrentPair(lines, index, clusterIDs, clusterIdZFrame);

					// Optional model signals used to help the user label faster
					score = getLabelDataViewHelper().getScore(currentPair);
					prediction = getLabelDataViewHelper().getPrediction(currentPair);

					// Progress message and a hint (prediction/score) for the current pair
					msg1 = getLabelDataViewHelper().getMsg1(index, totalPairs);
					msg2 = getLabelDataViewHelper().getMsg2(prediction, score);
					//String msgHeader = msg1 + msg2;

//					selectedOption = displayRecordsAndGetUserInput(getDSUtil().select(currentPair, displayCols), msg1, msg2);
					// Show selected columns for the pair and read user choice (0/1/2/9)
					selectedOption = displayRecordsAndGetUserInput(currentPair.select(zidAndFieldDefSelector.getCols()), msg1, msg2);
					// Keep running counts of positive/negative/not-sure labels
					getTrainingDataModel().updateLabellerStat(selectedOption, INCREMENT);
				printCurrentStats();
					if (selectedOption == QUIT_LABELING) {
						LOG.info("User has quit in the middle. Updating the records.");
						break;
					}
					// Merge the chosen label into the aggregated updates for writing later
					updatedRecords = getTrainingDataModel().updateRecords(selectedOption, currentPair, updatedRecords);
				}
				LOG.warn("Processing finished.");
				return updatedRecords;
			} catch (Exception e) {
				if (LOG.isDebugEnabled()) {
					e.printStackTrace();
				}
				LOG.warn("Labelling error has occured " + e.getMessage());
				throw new ZinggClientException("An error has occured while Labelling.", e);
			}
		} else {
			LOG.info("It seems there are no unmarked records at this moment. Please run findTrainingData job to build some pairs to be labelled and then run this labeler.");
			return null;
		}
	}

	
	/**
	 * Prints the current pair and helper messages, then waits for a valid user
	 * input and returns the selection.
	 */
	protected int displayRecordsAndGetUserInput(ZFrame<D,R,C> records, String preMessage, String postMessage) throws ZinggClientException {
		getLabelDataViewHelper().displayRecords(records, preMessage, postMessage);
		int selection = readCliInput();
		return selection;
	}


	int readCliInput() {
		// Reuse a single Scanner instance to avoid repeatedly allocating and leaking System.in wrappers
		Scanner sc = getInputScanner();

		while (!sc.hasNext(getAllowedSelectionsRegex())) {
			sc.next();
			System.out.println("Nope, please enter one of the allowed options!");
		}
		String word = sc.next();
		int selection = Integer.parseInt(word);

		return selection;
	}

	// Lazily-created, reusable Scanner tied to System.in; never close System.in in long-lived apps
	private transient Scanner inputScanner;

    //single read scanner , (follow donot repeat rule)
	private Scanner getInputScanner() {
		if (inputScanner == null) {
			// Construct once and reuse for the whole labeling session
			inputScanner = new Scanner(System.in);
		}
		return inputScanner;
	}

	protected String getAllowedSelectionsRegex() {	
		return ALLOWED_SELECTIONS_REGEX;
	}

	@Override
	public ITrainingDataModel<S, D, R, C> getTrainingDataModel() {	
		if (trainingDataModel==null) {
			this.trainingDataModel = new TrainingDataModel<S, D, R, C, T>(getContext(), getClientOptions());
		}
		return trainingDataModel;
    }

	public void setTrainingDataModel(ITrainingDataModel<S, D, R, C> trainingDataModel) {
		this.trainingDataModel = trainingDataModel;
	}

	
	public ILabelDataViewHelper<S, D, R, C> getLabelDataViewHelper() {
		if(labelDataViewHelper==null) {
			labelDataViewHelper = new LabelDataViewHelper<S,D,R,C,T>(getContext(), getClientOptions());
			labelDataViewHelper.initVerticalDisplayUtility(getDfObjectUtil());
		}
    	return labelDataViewHelper;
    }

	public void setLabelDataViewHelper(ILabelDataViewHelper<S, D, R, C> labelDataViewHelper) {
		this.labelDataViewHelper = labelDataViewHelper;
	}

	protected abstract DFObjectUtil<S, D, R, C> getDfObjectUtil();
}


