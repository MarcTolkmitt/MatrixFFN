/* ====================================================================
   Copyright 2024-2026 Marc Tolkmitt

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
==================================================================== */


// Ignore Spelling: FFN ILGPU

using MatrixFFN.Tools;
using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Timers;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;


namespace MatrixFFN
{
    /// <summary>
    /// Interaction logic for FFN_ILGPU_Window.xaml ( copy of 'FFN_Window',
    /// kept in step with it, with 'FFN_ILGPU' as network )
    /// </summary>
    public partial class FFN_ILGPU_Window : Window
    {
        /// <summary>
        /// created on: 15.12.26
        /// last edit: 27.12.26
        /// </summary>
        public Version version = new("0.9.0");
        /// <summary>
        /// the file name of the network of this window, without the directory ( 17.12.26 ):
        /// several windows can be open, each with its own network
        /// </summary>
        public string networkName;
        /// <summary>
        /// local FFN_ILGPU
        /// </summary>
        FFN_ILGPU network;
        /// <summary>
        /// Input data for the network.
        /// </summary>
        public double[][] inputArrayField = new double[ 1 ][];
        /// <summary>
        /// Output data for the network.
        /// </summary>
        public double[][] outputArrayField = new double[ 1 ][];
        /// <summary>
        /// localized X-Values for the chart ( moving the 'inputArrayField' 
        /// to the right position in the chart )
        /// </summary>
        double[] xValues = new double[ 1 ];
        /// <summary>
        /// localized Y-Values for the chart ( part of 'outputArrayField' )
        /// </summary>
        double[] yValues = new double[ 1 ];
        /// <summary>
        /// local result of a 'Predict'
        /// </summary>
        double[] predictValues = new double[ 1 ];
        /// <summary>
        /// Chart for the function's and the 
        /// predict's values.
        /// </summary>
        CanvasChart canvasChartWindow_Values;
        /// <summary>
        /// Chart for the error values.
        /// </summary>
        CanvasChart canvasChartWindow_Errors;
        /// <summary>
        /// Showing the network's design ( layers structure )
        /// </summary>
        CanvasTopic canvasTopicWindow_NetLayers;
        /// <summary>
        /// Flag to close the window for real and not just to hide it
        /// any more.
        /// </summary>
        public bool isNowToEnd = false;
        /// <summary>
        /// Flag for the automatic training ( stop is 0, pause is 1, auto is 2 ). 
        /// </summary>
        bool isAutomatic = false;
        /// <summary>
        /// All trained epochs of this network including the dropped generations
        /// of the automatic training ( the file version shows 'network.epochsNumber' ).
        /// </summary>
        long epochsTotal = 0;
        /// <summary>
        /// the working directory
        /// </summary>
        string workingDirectory;
        /// <summary>
        /// timer for the automatic loop
        /// </summary>
        Task? autoLoopTask;
        /// <summary>
        /// the thread of "train" ( 17.12.26 ): the network is freed only after it
        /// </summary>
        Thread? trainThread;
        /// <summary>
        /// the device of this window ( 17.12.26 ), null: 'MatrixILGPU.deviceChoice'
        /// </summary>
        DeviceChoice_ILGPU? deviceOfWindow;
        /// <summary>
        /// name and type of the device of the network
        /// </summary>
        public string deviceName
        {
            get { return ( network.deviceName ); }

        }   // end: deviceName
        /// <summary>
        /// storage from UI for threads: epochs count
        /// </summary>
        int textBoxInputEpochs;
        /// <summary>
        /// storage from UI for threads: block size, 1 = 'Fit' ( 19.12.26 )
        /// </summary>
        int textBoxInputBlock;
        /// <summary>
        /// temperature T for the next 'initialize network' ( 27.12.26 ), the last valid input
        /// </summary>
        double comboBoxTemperature = 1.0;
        /// <summary>
        /// storage from UI for threads: output node number
        /// </summary>
        int textBoxShowOut;
        /// <summary>
        /// storage from UI for threads: input node number
        /// </summary>
        int textBoxShowIn;
        /// <summary>
        /// storage from UI for threads: 'CheckBox' data parable
        /// </summary>
        bool datasetCheckParable;
        /// <summary>
        /// storage from UI for threads: 'CheckBox' data load
        /// </summary>
        bool datasetCheckLoad;
        /// <summary>
        /// storage from UI for threads: 'CheckBox' network init
        /// </summary>
        bool initCheck;

        /// <summary>
        /// Constructor to init all the components ( UI ), on the device of
        /// 'MatrixILGPU.deviceChoice' with the network file "FFN_ILGPU.network".
        /// </summary>
        public FFN_ILGPU_Window() : this( null, "FFN_ILGPU.network" )
        {

        }   // end: FFN_ILGPU_Window ( constructor )

        /// <summary>
        /// Constructor to init all the components ( UI ).
        /// <para>Every window has its own network on its own device ( 17.12.26 ),
        /// so several windows can calculate at the same time, e.g. one on the
        /// GPU and one on the CPU.</para>
        /// </summary>
        /// <param name="device">the device, null: 'MatrixILGPU.deviceChoice'</param>
        /// <param name="inNetworkName">the file name of the network, without the directory</param>
        /// <exception cref="InvalidOperationException">the device does not exist</exception>
        public FFN_ILGPU_Window( DeviceChoice_ILGPU? device, string inNetworkName )
        {
            // the device first: if it does not exist, nothing is created
            if ( device != null )
                MatrixILGPU.GetAccelerator( device.Value );
            deviceOfWindow = device;
            networkName = inNetworkName;
            InitializeComponent();
            ForwardUiSetStatusWorking( "Window is starting up...", 5 );

            canvasTopicWindow_NetLayers = new CanvasTopic( "a view of the net", 
                    ref _canvasNetLayers );

            workingDirectory = GetDirectory( );
            string fullFileName = workingDirectory + networkName;
            network = new FFN_ILGPU( canvasTopicWindow_NetLayers.topicField, true, fullFileName, deviceOfWindow );
            Title = $"{Title} - {networkName} - {network.deviceName}";

            SetLabelFileName();
            SetTextBoxNetLayers( canvasTopicWindow_NetLayers.workingTopic );

            canvasChartWindow_Values = new CanvasChart( "chart function values",
                    ref _canvasValues );

            canvasChartWindow_Errors = new CanvasChart( "chart error values",
                    ref _canvasErrors );

            ForwardUiStatusCheckDone( "Window starting is done." );

        }   // end: FFN_ILGPU_Window ( constructor )

        /// <summary>
        /// Delivers the working directory with the systems separator
        /// symbol.
        /// </summary>
        /// <returns>working directory...</returns>
        string GetDirectory()
        {
            string text =
                Directory.GetCurrentDirectory()
                + System.IO.Path.DirectorySeparatorChar;
            return (text);

        }   // end: GetDirectory

        /// <summary>
        /// Puts the correct filename into the label.
        /// </summary>
        void SetLabelFileName()
        {
            _labelFileName.Content = network.fileName;

        }   // end: SetLabelFileName

        /// <summary>
        /// Puts the text into the 'TextBox' for typing
        /// in the network's topic.
        /// </summary>
        /// <param name="text">wanted text</param>
        void SetTextBoxNetLayers(string text)
        {
            _textBoxNetLayers.Text = text;

        }   // end: SetTextBoxNetLayers

        /// <summary>
        /// Helper function converting an array field to string.
        /// </summary>
        /// <param name="dataField">the data set</param>
        /// <param name="linebreak">newline after every array ?</param>
        /// <returns>the string representation</returns>
        string ArrayToString(double[][] dataField, bool linebreak = false )
        {
            string text = "";

            foreach (double[] dataArray in dataField)
            {
                text += $" [ {string.Join(", ", dataArray)} ] ";
                if ( linebreak )
                    text += "\n";

            }
            text += "\n";
            return (text);


        }   // end: ArrayToString

        /// <summary>
        /// For the openness the choice of data source has to
        /// be cared for.
        /// </summary>
        /// <returns>0 is no choice, 1 is internal, 2 is loaded</returns>
        public int GetStatusDatasetCheck( )
        {
            int result = 0;
            if ( datasetCheckParable )
                result = 1;
            if ( datasetCheckLoad )
                result = 2;

            return ( result );

        }   // end: GetStatusDatasetCheck

        /// <summary>
        /// Used to disable the whole UI block for
        /// the dataset.
        /// </summary>
        public void DisableUiDataset()
        {
            _datasetCheckLoad.IsEnabled = false;
            _datasetCheckParable.IsEnabled = false;
            _buttonDatasetLoad.IsEnabled = false;
            _buttonDatasetParable.IsEnabled = false;
            _labelDatasetShowIn.IsEnabled = false;
            _labelDatasetShowOut.IsEnabled = false;
            _textBoxShowIn.IsEnabled = false;
            _textBoxShowOut.IsEnabled = false;

        }   // end: DisableUiDataset

        /// <summary>
        /// Used to enable the whole UI block for
        /// the dataset.
        /// </summary>
        public void EnableUiDataset( )
        {
            _datasetCheckLoad.IsEnabled = true;
            _datasetCheckParable.IsEnabled = true;
            _buttonDatasetLoad.IsEnabled = true;
            _buttonDatasetParable.IsEnabled = true;
            _labelDatasetShowIn.IsEnabled = true;
            _labelDatasetShowOut.IsEnabled = true;
            _textBoxShowIn.IsEnabled = true;
            _textBoxShowOut.IsEnabled = true;

        }   // end: EnableUiDataset

        /// <summary>
        /// Used to disable the whole UI block for
        /// the training and the prediction.
        /// </summary>
        public void DisableUiTrainPred()
        {
            _textBoxInputEpochs.IsEnabled = false;
            _comboBoxInputBlock.IsEnabled = false;
            _buttonTrain.IsEnabled = false;
            _buttonAutomatikTraining.IsEnabled = false;
            _buttonAutomatikTrainingStop.IsEnabled = false;
            _buttonPredict.IsEnabled = false;

        }   // end: DisableUiTrainPred

        /// <summary>
        /// Used to enable the whole UI block for
        /// the training and the prediction.
        /// </summary>
        public void EnableUiTrainPred( )
        {
            _textBoxInputEpochs.IsEnabled = true;
            _comboBoxInputBlock.IsEnabled = true;
            _buttonTrain.IsEnabled = true;
            if ( network.epochsNumber > 0 )
                _buttonAutomatikTraining.IsEnabled = true;
            //_buttonAutomatikTrainingStop.IsEnabled = true;
            _buttonPredict.IsEnabled = true;

        }   // end: EnableUiTrainPred

        /// <summary>
        /// Used to disable the whole UI during the automatic training.
        /// Only the stop button stays usable.
        /// </summary>
        public void DisableUiAutomatic( )
        {
            _buttonLoad.IsEnabled = false;
            _buttonLoadOf.IsEnabled = false;
            _buttonSave.IsEnabled = false;
            _buttonSaveAs.IsEnabled = false;
            _textBoxNetLayers.IsEnabled = false;
            _buttonInit.IsEnabled = false;
            _comboBoxTemperature.IsEnabled = false;
            DisableUiDataset( );
            DisableUiTrainPred( );
            _buttonAutomatikTrainingStop.IsEnabled = true;
            canvasChartWindow_Values.kindLocked = true;     // no 'Predict' from the views while learning ( 22.12.26 )

        }   // end: DisableUiAutomatic

        /// <summary>
        /// Used to enable the UI again after the automatic training.
        /// </summary>
        public void EnableUiAutomatic( )
        {
            _buttonLoad.IsEnabled = true;
            _buttonLoadOf.IsEnabled = true;
            _buttonSave.IsEnabled = true;
            _buttonSaveAs.IsEnabled = true;
            _textBoxNetLayers.IsEnabled = true;
            _buttonInit.IsEnabled = ( _topicCheck.IsChecked == true );
            _comboBoxTemperature.IsEnabled = _buttonInit.IsEnabled;
            EnableUiDataset( );
            EnableUiTrainPred( );
            _buttonAutomatikTrainingStop.IsEnabled = false;
            canvasChartWindow_Values.kindLocked = false;

        }   // end: EnableUiAutomatic

        /// <summary>
        /// Shows the two lines in the chart windows. Usually done
        /// after 'Predict' ( called from it ).
        /// </summary>
        /// <param name="titleText">the special header</param>
        /// <param name="predictArray">results of the predict for the chosen input/output nodes</param>
        public void ShowPredict( string titleText, double[] predictArray )
        {
            canvasChartWindow_Values.DataClear();
            canvasChartWindow_Values.titleText = titleText;
            canvasChartWindow_Values.DataAdd( xValues, yValues );
            canvasChartWindow_Values.DataAdd( xValues, predictArray );
            // the views for more inputs ( right mouse button, 22.12.26 ) get all patterns and 'Predict'
            if ( datasetCheckLoad )
                canvasChartWindow_Values.DataSetNetwork( network.localInputArrayField,
                    network.localOutputArrayField, network.Predict, textBoxShowIn, textBoxShowOut );
            else
                canvasChartWindow_Values.DataSetNetwork( inputArrayField, outputArrayField,
                    network.Predict, textBoxShowIn, textBoxShowOut );
            canvasChartWindow_Values.ShowChart();

            canvasChartWindow_Errors.DataClear();
            canvasChartWindow_Errors.titleText = "epochs number to error sum";
            canvasChartWindow_Errors.DataAdd( network.listEpochs, network.listErrorAmount );
            canvasChartWindow_Errors.SetShowNoOfData( 10 );
            canvasChartWindow_Errors.ShowChart();

        }   // end: ShowPredict

        // -----------------    UI forward StatusBar

        /// <summary>
        /// Helper function for the text ion the status bar.
        /// </summary>
        /// <param name="neuerText">the new text</param>
        void ForwardUiStatusText( string neuerText )
        {
            Action forward = new Action( () =>
            {
                _statusText.Content = neuerText;
                _statusText.UpdateLayout();
            } );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiStatusText

        /// <summary>
        /// Helper function for the percentage of the progress bar.
        /// </summary>
        /// <param name="percent">percentage</param>
        void ForwardUiStatusProgress( int percent )
        {
            Action forward = new Action( () =>
            {
                _statusProgress.Value = percent;
                _statusProgress.UpdateLayout();

            } );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiStatusProgress

        /// <summary>
        /// The color 'red' for the 'CheckBox' status bar and
        /// the message text in it. Start means he is no longer idle ( 'green' ).
        /// </summary>
        /// <param name="text">text in the status bar</param>
        void ForwardUiStatusCheckStart( string text )
        {
            Action forward = new Action( ( ) =>
            {
                _statusCheck.Background = Brushes.Red;
                _statusCheck.UpdateLayout();
                ForwardUiStatusText( text );
                ForwardUiStatusProgress( 0 );
            } );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiStatusCheckStart

        /// <summary>
        /// The color 'green' for the 'CheckBox' status bar and
        /// the message text in it. Done means he is now idle ( not 'red' ).
        /// </summary>
        /// <param name="text">text in the status bar</param>
        public void ForwardUiStatusCheckDone( string text )
        {
            Action forward = new Action( ( ) =>
            {
                _statusCheck.Background = Brushes.Green;
                _statusCheck.UpdateLayout();
                ForwardUiStatusText( text );
                ForwardUiStatusProgress( 100 );

            }
                );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiStatusCheckDone

        /// <summary>
        /// The at work color 'orange' for the 'CheckBox' status bar and
        /// the message text in it. The percentage for the progress.
        /// </summary>
        /// <param name="text">text in the status bar</param>
        /// <param name="percent">percentage of the progress</param>
        public void ForwardUiSetStatusWorking( string text, int percent )
        {
            Action forward = new Action( ( ) =>
            {
                _statusCheck.Background = Brushes.Orange;
                _statusCheck.UpdateLayout();
                ForwardUiStatusText( text );
                ForwardUiStatusProgress( percent );
                _statusBar.UpdateLayout();

            }
                );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiSetStatusWorking

        // --------------------------------     AutomaticLoop

        /// <summary>
        /// Thread able function for the automatic training. The thread 
        /// is nice in .Net-ways -
        /// finishing every action in its window. Being hold on priority settings.
        /// </summary>
        public void AutomaticLoop( )
        {
            while ( isAutomatic )
            {
                // training in intervals ( save/reload for the better approximation )
                double errorNow = network.listErrorAmount.Last();
                int datasetChoice = GetStatusDatasetCheck();
                
                // intern example's dataset is always there from here on
                if ( ( datasetChoice == 1 ) && ( textBoxInputBlock == 1 ) )
                    network.Fit( inputArrayField, outputArrayField, textBoxInputEpochs );
                if ( ( datasetChoice == 1 ) && ( textBoxInputBlock > 1 ) )
                    network.FitBlock( inputArrayField, outputArrayField, textBoxInputEpochs, textBoxInputBlock );
                // loading the old network is not destroying the local data
                if ( ( datasetChoice == 2 ) && ( textBoxInputBlock == 1 ) )
                    network.Fit_LocalData( textBoxInputEpochs );
                if ( ( datasetChoice == 2 ) && ( textBoxInputBlock > 1 ) )
                    network.FitBlock( network.localInputArrayField, network.localOutputArrayField,
                        textBoxInputEpochs, textBoxInputBlock );
                epochsTotal += textBoxInputEpochs;
                if ( !isAutomatic )
                {   // stop was pressed: the interrupted generation is dropped
                    network.LoadData( network.fileName );
                    ForwardUiShowText( network.fitText );
                    ForwardUiPredictNow();
                    break;
                }
                if ( errorNow <= network.listErrorAmount.Last() )
                    network.LoadData( network.fileName );
                else
                    network.SaveData( network.fileName );
                ForwardUiShowText( network.fitText );
                ForwardUiPredictNow();

            }

        }   // end: AutomaticLoop

        //  ------------------------------- UI forward

        /// <summary>
        /// Helper function serving the 'text' to the 'TextBox'.
        /// Mostly used for the 'Fit'-string.
        /// </summary>
        /// <param name="text">the message</param>
        private void ForwardUiShowText( string text )
        {
            Action forward = new Action( () =>
            {
                _textBlockOutput.Text = $"epochs of the file version: {network.epochsNumber}, "
                    + $"total epochs: {epochsTotal}\n" + text;
            } );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiShowText

        /// <summary>
        /// UI send.
        /// </summary>
        public void ForwardUiPredictNow( )
        {
            Action forward = new Action( ( ) =>
                { _ButtonPredict_Click( new object(), new RoutedEventArgs() ); }
                );
            Dispatcher.Invoke( forward, DispatcherPriority.Normal );

        }   // end: ForwardUiPredictNow

        // -----------------------------------      Event handling

        /// <summary>
        /// Event handler for the closing of the window.
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _Window_Closing( object sender, System.ComponentModel.CancelEventArgs e )
        {
            // the window ends for real ( 17.12.26, not only hidden like 'FFN_Window' ):
            // its network and the device are freed, a new window can take any device
            // the automatic training ends with the window ( like the stop button )
            isAutomatic = false;
            canvasTopicWindow_NetLayers.isNowToEnd = true;
            canvasTopicWindow_NetLayers.Close();
            canvasChartWindow_Values.isNowToEnd = true;
            canvasChartWindow_Values.Close();
            canvasChartWindow_Errors.isNowToEnd = true;
            canvasChartWindow_Errors.Close();
            // the network is freed after the running work ( automatic, "train" ):
            // freeing it while a thread still calculates crashed ( 17.12.26 )
            Task? running = autoLoopTask;
            Thread? training = trainThread;
            FFN_ILGPU closingNetwork = network;
            Task.Run( ( ) =>
            {   // wait for the work, then free
                running?.Wait( );
                training?.Join( );
                closingNetwork.Dispose( );

            } );   // end: wait for the work, then free

        }   // end: _Window_Closing

        /// <summary>
        /// Event handler: _ButtonLoad_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonLoad_Click( object sender, RoutedEventArgs e )
        {
            ForwardUiSetStatusWorking( "loading using standard filename... ", 25 );
            SetLabelFileName();
            if ( File.Exists( network.fileName ) )
            {
                try
                {
                    network.LoadData( network.fileName );

                }
                catch ( Exception ex )
                {   // a broken or old file: the network stays as it was
                    ForwardUiStatusCheckStart( $"loading aborted: {ex.Message}" );   // red like at the start
                    return;

                }   // end: a broken or old file
                epochsTotal = network.epochsNumber;
                // show the loaded data
                canvasTopicWindow_NetLayers.workingTopic = network.workingTopic;
                canvasTopicWindow_NetLayers.ShowTopic();

                _textBoxNetLayers.Text = canvasTopicWindow_NetLayers.workingTopic;
                _comboBoxTemperature.Text = network.temperature.ToString( CultureInfo.InvariantCulture );   // T of the loaded net ( 27.12.26 )
                _initCheck.IsChecked = true;

            }
            ForwardUiStatusCheckDone( "done loading using standard filename." );

        }   // end: _ButtonLoad_Click

        /// <summary>
        /// Event handler: _ButtonLoadOf_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonLoadOf_Click( object sender, RoutedEventArgs e )
        {
            ForwardUiSetStatusWorking( "loading with chosen filename...", 25 );
            // Configure open file dialog box
            var dialog = new Microsoft.Win32.OpenFileDialog();
            dialog.FileName = "FFN_ILGPU"; // Default file name
            dialog.DefaultExt = ".network"; // Default file extension
            dialog.Filter = "network save file (.network)|*.network"; // Filter files by extension
            dialog.DefaultDirectory = workingDirectory;

            // Show open file dialog box
            bool? result = dialog.ShowDialog( this );   // owned by this window ( 17.12.26 )

            // Process open file dialog box results
            if ( result == true )
            {
                // Open document
                string oldFileName = network.fileName;
                network.fileName = dialog.FileName;
                SetLabelFileName();
                try
                {
                    network.LoadData( network.fileName );

                }
                catch ( Exception ex )
                {   // a broken or old file: the network and its filename stay as they were
                    network.fileName = oldFileName;
                    SetLabelFileName();
                    ForwardUiStatusCheckStart( $"loading aborted: {ex.Message}" );   // red like at the start
                    return;

                }   // end: a broken or old file
                epochsTotal = network.epochsNumber;
                // show the loaded data
                canvasTopicWindow_NetLayers.workingTopic = network.workingTopic;
                canvasTopicWindow_NetLayers.ShowTopic();

                _textBoxNetLayers.Text = canvasTopicWindow_NetLayers.workingTopic;
                _comboBoxTemperature.Text = network.temperature.ToString( CultureInfo.InvariantCulture );   // T of the loaded net ( 27.12.26 )
                _initCheck.IsChecked = true;

            }
            else
                MessageBox.Show( this, "No load was done.",
                    "File error", MessageBoxButton.OK, MessageBoxImage.Error );

            ForwardUiStatusCheckDone( "done loading with chosen filename." );

        }   // end: _ButtonLoadOf_Click

        /// <summary>
        /// Event handler: _ButtonSave_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonSave_Click( object sender, RoutedEventArgs e )
        {
            ForwardUiSetStatusWorking( "saving with standard filename...", 25 );
            SetLabelFileName();
            network.SaveData( network.fileName );
            _ButtonPredict_Click( sender, e );
            ForwardUiStatusCheckDone( "done saving with standard filename." );

        }   // end: _ButtonSave_Click

        /// <summary>
        /// Event handler: _ButtonSaveAs_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonSaveAs_Click( object sender, RoutedEventArgs e )
        {
            ForwardUiSetStatusWorking( "saving network with chosen filename...", 25 );
            // Configure save file dialog box
            var dialog = new Microsoft.Win32.SaveFileDialog();
            dialog.FileName = "FFN_ILGPU"; // Default file name
            dialog.DefaultExt = ".network"; // Default file extension
            dialog.Filter = "network save file (.network)|*.network"; // Filter files by extension
            dialog.DefaultDirectory = workingDirectory;

            // Show save file dialog box
            bool? result = dialog.ShowDialog( this );   // owned by this window ( 17.12.26 )

            // Process save file dialog box results
            if ( result == true )
            {
                // Save document
                network.fileName = dialog.FileName;
                SetLabelFileName();
                network.SaveData( network.fileName );

            }
            else
                MessageBox.Show( this, "No save was done.",
                    "File error", MessageBoxButton.OK, MessageBoxImage.Error );

            ForwardUiStatusCheckDone( "done saving network with chosen filename." );

        }   // end: _ButtonSaveAs_Click

        /// <summary>
        /// Event handler: text changed in the 'TextBox'
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxNetLayers_TextChanged( object sender, TextChangedEventArgs e )
        {
            _initCheck.IsChecked = false;
            if ( canvasTopicWindow_NetLayers.ParseTopic( _textBoxNetLayers.Text,
                    ref network.layersTopic ) )
                _topicCheck.IsChecked = true;
            else
                _topicCheck.IsChecked = false;

            if ( _topicCheck.IsChecked == true )
            {
                canvasTopicWindow_NetLayers.ShowTopic();
                _textBoxInputEpochs.Text = IntervalForTopic( network.layersTopic ).ToString();

            }

        }   // end: _TextBoxNetLayers_TextChanged

        /// <summary>
        /// Interval ( 'epochs' ) of the automatic training depending on the network ( 21.12.26: "Vom Netz abhängig machen.
        /// Ich habe bei der Parabel mit 250 gute Ergebnisse gehabt." ). Measured with the parable and the window's 'AutomaticLoop'
        /// ( KettenTest K13/K14, 16 networks each ): up to 2 hidden layers 250 is best ( 2-40-20-1: all 16 under 0.27 after 9000 epochs ),
        /// from 3 hidden layers on 2500 ( 2-40-20-10-1: 15 of 16 against 11 with 250 ). The field can still be changed by hand.
        /// <para>24.12.26: taken over from 'FFN_Window', where it was measured ( with 'FFN' ).</para>
        /// </summary>
        /// <param name="topic">layers of the network, inputs first</param>
        /// <returns>epochs per interval</returns>
        static int IntervalForTopic( int[] topic )
        {
            int hiddenLayers = ( topic == null ) ? 0 : topic.Length - 2;
            return ( ( hiddenLayers >= 3 ) ? 2500 : 250 );

        }   // end: IntervalForTopic

        /// <summary>
        /// Event handler: _ButtonDatasetParable_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonDatasetParable_Click( object sender, RoutedEventArgs e )
        {
            // dataset has to fit to the network
            if ( ( network.layersTopic[ 0 ] != 2 )
                || ( network.layersTopic[ ^1 ] != 1 ) )
            {
                Message.Show( "The network has to fit to the data, abort ! Nothing done...", this );
                return;

            }
            ForwardUiSetStatusWorking( "creating test dataset: parable", 25 );
            // order the 'CheckBox's
            canvasChartWindow_Values.useLines = true;
            canvasChartWindow_Values.DataClear();
            inputArrayField = new double[ 21 ][];
            outputArrayField = new double[ 21 ][];
            xValues = new double[ 21 ];
            yValues = new double[ 21 ];
            int.TryParse( _textBoxShowIn.Text, out int showIn );     // an empty field gives 0
            int.TryParse( _textBoxShowOut.Text, out int showOut );
            showIn = Math.Clamp( showIn, 0, 1 );     // parable: 2 inputs, 1 output
            showOut = Math.Clamp( showOut, 0, 0 );
            for ( int pos = 0; pos < 21; pos++ )
            {
                inputArrayField[ pos ] = new double[ 2 ]
                    { ( pos - 10 ), ( pos - 10 ) };
                xValues[ pos ] = inputArrayField[ pos ][ showIn ];
                outputArrayField[ pos ] = new double[ 1 ]
                    { ( Math.Pow( pos - 10, 2 ) ) };
                yValues[ pos ] = outputArrayField[ pos ][ showOut ];
            }

            // dataset created, show it now
            _datasetCheckLoad.IsChecked = false;   // otherwise 'train' takes the loaded data ( 17.12.26 )
            _datasetCheckParable.IsChecked = true;
            canvasChartWindow_Values.titleText = "Parable [ -10, 10 ]";
            canvasChartWindow_Values.DataAdd( xValues, yValues );
            canvasChartWindow_Values.ShowChart();
            canvasTopicWindow_NetLayers.ShowTopic();
            _labelLoadDataset.Content = "intern dataset parable";
            EnableUiTrainPred( );   // like after loading from Excel, also after a failed load ( 17.12.26 )

            ForwardUiStatusCheckDone( "done creating test dataset: parable." );

        }   // end: _ButtonDatasetParable_Click

        /// <summary>
        /// Event handler: _ButtonDatasetLoad_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonDatasetLoad_Click( object sender, RoutedEventArgs e )
        {
            // order the 'CheckBox's
            _datasetCheckLoad.IsChecked = false;
            _datasetCheckParable.IsChecked = false;
            _textBoxShowIn.Text = "0";
            _textBoxShowOut.Text = "0";
            // network input/output has to be compatible or what? 
            // no topic for the UI
            _labelLoadDataset.Content = "";
            canvasChartWindow_Values.useLines = false;
            canvasChartWindow_Values.DataClear( );
            // if it is inititet
            try
            {
                //network.LoadDataFromExcel( "", 0, true );
                bool ok = network.LoadDataFromExcel( "", 0, false, 2, 1 );
                if ( !ok )
                {
                    MessageBox.Show( this, "Loading was not successful !",
                        "Nothing was loaded!",
                        MessageBoxButton.OK, MessageBoxImage.Warning );
                    DisableUiTrainPred();
                    return;

                }

            }
            catch ( ArgumentException aEx )
            {
                string boxText = $"{aEx.Message} -> \n{aEx.ParamName}";
                MessageBox.Show( this, boxText,
                    "Excel file's data does not fit !",
                    MessageBoxButton.OK, MessageBoxImage.Warning );
                DisableUiTrainPred( );   // the old dataset must not be used any more ( 17.12.26 )
                return;

            }
            // order the 'CheckBox's
            _datasetCheckLoad.IsChecked = true;
            EnableUiTrainPred( );
            _labelLoadDataset.Content = network.myData.fileName;

            xValues = new double[ network.localInputArrayField.Length ];
            yValues = new double[ network.localOutputArrayField.Length ];
            int showIn = int.Parse( _textBoxShowIn.Text );
            int showOut = int.Parse( _textBoxShowOut.Text );
            for ( int pos = 0; pos < network.localInputArrayField.Length; pos++ )
            {
                xValues[ pos ] = network.localInputArrayField[ pos ][ showIn ];
                yValues[ pos ] = network.localOutputArrayField[ pos ][ showOut ];
            }
            canvasChartWindow_Values.titleText =
                $"nodes# input: {showIn} output: {showOut} ";
            canvasChartWindow_Values.DataAdd( xValues, yValues );
            canvasChartWindow_Values.ShowChart( );
            canvasTopicWindow_NetLayers.ShowTopic( );

            _topicCheck.IsChecked = true;

        }   // end: _ButtonDatasetLoad_Click

        /// <summary>
        /// Try to get a double-click ( tricky input pattern )
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _CanvasNetLayers_MouseDown( object sender, MouseButtonEventArgs e )
        {
            // try to get double-click -> it will open a window
            if ( e.ChangedButton == MouseButton.Left && e.ClickCount == 2 )
            {   // 2 clicks
                canvasTopicWindow_NetLayers.ShowWindow();

            }

        }   // end: _CanvasNetLayers_MouseDown

        /// <summary>
        /// Try to get a double-click ( tricky input pattern )
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _CanvasValues_MouseDown( object sender, MouseButtonEventArgs e )
        {
            // try to get double-click -> it will open a window
            if ( e.ChangedButton == MouseButton.Left && e.ClickCount == 2 )
            {   // 2 clicks
                canvasChartWindow_Values.ShowWindow();

            }

        }   // end: _CanvasValues_MouseDown

        /// <summary>
        /// Try to get a double-click ( tricky input pattern )
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _CanvasErrors_MouseDown( object sender, MouseButtonEventArgs e )
        {
            // try to get double-click -> it will open a window
            if ( e.ChangedButton == MouseButton.Left && e.ClickCount == 2 )
            {   // 2 clicks
                canvasChartWindow_Errors.ShowWindow();

            }

        }   // end: _CanvasErrors_MouseDown

        /// <summary>
        /// Event handler: _ButtonInit_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonInit_Click( object sender, RoutedEventArgs e )
        {
            ForwardUiSetStatusWorking( "creating the new network ...", 25 );
            canvasTopicWindow_NetLayers.workingTopic = _textBoxNetLayers.Text;
            canvasTopicWindow_NetLayers.ParseTopic( canvasTopicWindow_NetLayers.workingTopic,
                    ref canvasTopicWindow_NetLayers.topicField );
            _initCheck.IsChecked = true;
            _datasetCheckParable.IsChecked = false;
            _datasetCheckLoad.IsChecked = false;
            string fullFileName = GetDirectory() + networkName;
            network.Dispose( );
            network = new FFN_ILGPU( canvasTopicWindow_NetLayers.topicField, true, fullFileName, deviceOfWindow, comboBoxTemperature );
            epochsTotal = 0;

            ForwardUiStatusCheckDone( "done creating the new network." );

        }   // end: _ButtonInit_Click

        /// <summary>
        /// Event handler: _ButtonPredict_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonPredict_Click( object sender, RoutedEventArgs e )
        {
            int showIn = textBoxShowIn;
            int showOut = textBoxShowOut;
            if ( initCheck
                && datasetCheckParable )
            {
                var predictArray = new double[ xValues.Length ];
                for ( int pos = 0; pos < xValues.Length; pos++ )
                {
                    double[] result = network.Predict( inputArrayField[ pos ] );
                    predictArray[ pos ] = Math.Round( result[ showOut ], 2 );

                }

                ShowPredict( "Parable [ -10, 10 ] + Predict", predictArray );

            }

            if ( initCheck
                && datasetCheckLoad )
            {
                var predictArray = new double[ xValues.Length ];
                for ( int pos = 0; pos < xValues.Length; pos++ )
                {
                    double[] result = network.Predict( network.localInputArrayField[ pos ] );
                    predictArray[ pos ] = Math.Round( result[ showOut ], 2 );

                }

                ShowPredict( 
                    $"nodes# input: {showIn} output: {showOut} + Predict",
                    predictArray );

            }
            ForwardUiStatusCheckDone( "Predict done." );

        }   // end: _ButtonPredict_Click

        /// <summary>
        /// Event handler: _DatasetCheckParable_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _DatasetCheckParable_Click( object sender, RoutedEventArgs e )
        {
            if ( _datasetCheckLoad.IsChecked == true )
            {
                _datasetCheckLoad.IsChecked = false;
                _ButtonDatasetParable_Click( sender, e );

            }

        }   // end: _DatasetCheckParable_Click

        /// <summary>
        /// Event handler: _DatasetCheckLoad_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _DatasetCheckLoad_Click( object sender, RoutedEventArgs e )
        {
            if ( _datasetCheckParable.IsChecked == true )
            {
                _datasetCheckParable.IsChecked = false;
                _ButtonDatasetLoad_Click( sender, e );

            }

        }   // end: _DatasetCheckLoad_Click

        /// <summary>
        /// Event handler: _TextBoxInputEpochs_PreviewTextInput
        /// <para>text input from any source works via the preview-versions</para>
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxInputEpochs_PreviewTextInput( object sender, TextCompositionEventArgs e )
        {
            Regex regex = new("[0-9]+");
            e.Handled = !regex.IsMatch( e.Text );

        }   // end: _TextBoxInputEpochs_PreviewTextInput

        /// <summary>
        /// Event handler: _ButtonAutomaticTraining_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonAutomaticTraining_Click( object sender, RoutedEventArgs e )
        {
            bool networkOK = true;
            // order the 'CheckBox's ( like in '_ButtonTrain_Click' )
            networkOK &= ( ( _datasetCheckLoad.IsChecked == true )
                    || ( _datasetCheckParable.IsChecked == true ) );
            networkOK &= ( _topicCheck.IsChecked == true );
            networkOK &= ( _initCheck.IsChecked == true );
            // training in intervals ( start/resume for the 'automaticLoopThread' )
            if ( !isAutomatic && networkOK )
            {
                isAutomatic = true;
                autoLoopTask = new Task ( 
                    () =>
                    {
                        ForwardUiStatusCheckStart( 
                            $"automatic 'Train' over {textBoxInputEpochs} epochs: start..." );
                        string doneText = $"automatic 'Train' over {textBoxInputEpochs} epochs: done";
                        bool aborted = false;
                        try
                        {
                            while ( isAutomatic )
                                AutomaticLoop();

                        }
                        catch ( Exception ex )
                        {   // an error ends the automatic training
                            isAutomatic = false;
                            aborted = true;
                            doneText = $"automatic 'Train' aborted: {ex.Message}";

                        }
                        finally
                        {   // the UI comes back in any case
                            Dispatcher.Invoke( EnableUiAutomatic );

                        }
                        if ( aborted )
                            ForwardUiStatusCheckStart( doneText );   // red like at the start
                        else
                            ForwardUiStatusCheckDone( doneText );

                    } );
                autoLoopTask.Start( );
                DisableUiAutomatic( );

            }
            else
                isAutomatic = false;


        }   // end: _ButtonAutomaticTraining_Click

        /// <summary>
        /// Event handler: _ButtonAutomaticTrainingStop_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonAutomaticTrainingStop_Click( object sender, RoutedEventArgs e )
        {
            isAutomatic = false;
            //autoLoopTimer.Stop();

        }   // end: _ButtonAutomaticTrainingStop_Click

        /// <summary>
        /// Event handler: _TextBoxNoInput_PreviewTextInput
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxNoInput_PreviewTextInput( object sender, TextCompositionEventArgs e )
        {
            Regex regex = new("[0-9]+");
            e.Handled = !regex.IsMatch( e.Text );

        }   // end: _TextBoxNoInput_PreviewTextInput

        /// <summary>
        /// Event handler: _ButtonTrain_Click
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ButtonTrain_Click( object sender, RoutedEventArgs e )
        {
            bool networkOK = true;
            // order the 'CheckBox's
            networkOK &= ( ( _datasetCheckLoad.IsChecked == true )
                    || ( _datasetCheckParable.IsChecked == true ) );
            networkOK &= ( _topicCheck.IsChecked == true );
            networkOK &= ( _initCheck.IsChecked == true );
            // status has to be OK
            int datasetChoice = GetStatusDatasetCheck();
            if ( networkOK )
            {   // the UI is locked during the training like in the automatic training
                DisableUiAutomatic( );
                _buttonAutomatikTrainingStop.IsEnabled = false;

            }
            Thread workIt = trainThread = new Thread( ( ) =>
            {
                if ( networkOK )
                {
                    try
                    {
                        ForwardUiStatusCheckStart( $"Train for {textBoxInputEpochs} epochs: start..." );
                        string fitText = "";
                        if ( ( datasetChoice == 1 ) && ( textBoxInputBlock == 1 ) )
                            fitText = network.Fit( inputArrayField, outputArrayField, textBoxInputEpochs );
                        if ( ( datasetChoice == 1 ) && ( textBoxInputBlock > 1 ) )
                            fitText = network.FitBlock( inputArrayField, outputArrayField,
                                textBoxInputEpochs, textBoxInputBlock );
                        if ( ( datasetChoice == 2 ) && ( textBoxInputBlock == 1 ) )
                            fitText = network.Fit_LocalData( textBoxInputEpochs );
                        if ( ( datasetChoice == 2 ) && ( textBoxInputBlock > 1 ) )
                            fitText = network.FitBlock( network.localInputArrayField, network.localOutputArrayField,
                                textBoxInputEpochs, textBoxInputBlock );
                        epochsTotal += textBoxInputEpochs;
                        network.SaveData( network.fileName );
                        ForwardUiShowText( fitText );
                        ForwardUiPredictNow( );
                        ForwardUiStatusCheckDone( $"Train for {textBoxInputEpochs} epochs: done" );

                    }
                    catch ( Exception ex )
                    {   // an error ends the training
                        ForwardUiStatusCheckStart( $"Train aborted: {ex.Message}" );   // red like at the start

                    }
                    finally
                    {   // the UI comes back in any case
                        Dispatcher.Invoke( EnableUiAutomatic );

                    }

                }

            }
                );
            workIt.IsBackground = true;   // the training ends with the program ( 17.12.26 )
            workIt.Start();

        }   // end: _ButtonTrain_Click

        /// <summary>
        /// Event handler: _TextBoxShowIn_PreviewTextInput
        /// <para>text input from any source works via the preview-versions</para>
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxShowIn_PreviewTextInput( object sender, TextCompositionEventArgs e )
        {
            Regex regex = new("[0-9]+");
            e.Handled = !regex.IsMatch( e.Text );

        }   // end: _TextBoxShowIn_PreviewTextInput

        /// <summary>
        /// Event handler: _TextBoxShowOut_PreviewTextInput
        /// <para>text input from any source works via the preview-versions</para>
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxShowOut_PreviewTextInput( object sender, TextCompositionEventArgs e )
        {
            Regex regex = new("[0-9]+");
            e.Handled = !regex.IsMatch( e.Text );

        }   // end: _TextBoxShowOut_PreviewTextInput

        /// <summary>
        /// Event handler: _TextBoxShowIn_TextChanged
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxShowIn_TextChanged( object sender, TextChangedEventArgs e )
        {
            if ( !_initCheck.IsChecked == true )
                return;
            if ( !int.TryParse( _textBoxShowIn.Text, out int showIn )
                || !int.TryParse( _textBoxShowOut.Text, out int showOut ) )
                return;   // while typing the field can be empty
            if ( showIn < 0 )
                showIn = 0;
            if ( showIn >= network.layersTopic[ 0 ] )
                showIn = ( network.layersTopic[ 0 ] - 1 );
            if ( showOut < 0 )
                showOut = 0;
            if ( showOut >= network.layersTopic[ ^1 ] )
                showOut = ( network.layersTopic[ ^1 ] - 1 );
            if ( ( _initCheck.IsChecked == true )
                && ( _datasetCheckParable.IsChecked == true ) )
            {
                for ( int pos = 0; pos < xValues.Length; pos++ )
                {
                    xValues[ pos ] = inputArrayField[ pos ][ showIn ];
                    yValues[ pos ] = outputArrayField[ pos ][ showOut ];
                }

            }   // end: _datasetCheckParable.IsChecked

            if ( ( _initCheck.IsChecked == true )
                && ( _datasetCheckLoad.IsChecked == true ) )
            {
                for ( int pos = 0; pos < xValues.Length; pos++ )
                {
                    xValues[ pos ] = network.localInputArrayField[ pos ][ showIn ];
                    yValues[ pos ] = network.localOutputArrayField[ pos ][ showOut ];
                }

            }   // end: _datasetCheckLoad.IsChecked
            textBoxShowIn = showIn;

        }   // end: _TextBoxShowIn_TextChanged

        /// <summary>
        /// Event handler: _TextBoxShowOut_TextChanged
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxShowOut_TextChanged( object sender, TextChangedEventArgs e )
        {
            if ( !_initCheck.IsChecked == true )
                return;
            if ( !int.TryParse( _textBoxShowIn.Text, out int showIn )
                || !int.TryParse( _textBoxShowOut.Text, out int showOut ) )
                return;   // while typing the field can be empty
            if ( showIn < 0 )
                showIn = 0;
            if ( showIn >= network.layersTopic[ 0 ] )
                showIn = ( network.layersTopic[ 0 ] - 1 );
            if ( showOut < 0 )
                showOut = 0;
            if ( showOut >= network.layersTopic[ ^1 ] )
                showOut = ( network.layersTopic[ ^1 ] - 1 );
            if ( _datasetCheckParable.IsChecked == true )
            {
                for ( int pos = 0; pos < xValues.Length; pos++ )
                {
                    xValues[ pos ] = inputArrayField[ pos ][ showIn ];
                    yValues[ pos ] = outputArrayField[ pos ][ showOut ];
                }

            }   // end: _datasetCheckParable.IsChecked

            if ( _datasetCheckLoad.IsChecked == true )
            {
                for ( int pos = 0; pos < xValues.Length; pos++ )
                {
                    xValues[ pos ] = network.localInputArrayField[ pos ][ showIn ];
                    yValues[ pos ] = network.localOutputArrayField[ pos ][ showOut ];
                }

            }   // end: _datasetCheckLoad.IsChecked
            textBoxShowOut = showOut;

        }   // end: _TextBoxShowOut_TextChanged

        /// <summary>
        /// Event handler: _TextBoxInputEpochs_TextChanged
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TextBoxInputEpochs_TextChanged( object sender, TextChangedEventArgs e )
        {
            // while typing the field can be empty: the last valid number stays
            if ( int.TryParse( _textBoxInputEpochs.Text, out int epochs ) && ( epochs > 0 ) )
                textBoxInputEpochs = epochs;

        }   // end: _TextBoxInputEpochs_TextChanged

        /// <summary>
        /// Event handler: _ComboBoxInputBlock_TextChanged
        /// <para>block size for 'FitBlock', 1 is 'Fit' ( 19.12.26; 20.12.26: 'ComboBox' to choose or type )</para>
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ComboBoxInputBlock_TextChanged( object sender, TextChangedEventArgs e )
        {
            // while typing the field can be empty: the last valid number stays
            if ( int.TryParse( _comboBoxInputBlock.Text, out int block ) && ( block > 0 ) )
                textBoxInputBlock = block;

        }   // end: _ComboBoxInputBlock_TextChanged

        /// <summary>
        /// Event handler: _ComboBoxTemperature_TextChanged
        /// <para>temperature T of the sigmoid for 'initialize network' ( 27.12.26 ), '0,5' or '0.5'</para>
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _ComboBoxTemperature_TextChanged( object sender, TextChangedEventArgs e )
        {
            // while typing the field can be empty: the last valid number stays
            if ( double.TryParse( _comboBoxTemperature.Text.Replace( ',', '.' ), NumberStyles.Float,
                    CultureInfo.InvariantCulture, out double t ) && ( t > 0 ) && !double.IsInfinity( t ) )
                comboBoxTemperature = t;

        }   // end: _ComboBoxTemperature_TextChanged

        /// <summary>
        /// Event handler: Window_Loaded
        /// <para>Used to reflect the data for the coming worker
        /// thread. Later the 'changed'-event will do this.</para>
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void Window_Loaded( object sender, RoutedEventArgs e )
        {
            initCheck = ( _initCheck.IsChecked == true );
            datasetCheckParable = ( _datasetCheckParable.IsChecked == true );
            datasetCheckLoad = ( _datasetCheckLoad.IsChecked == true );
            textBoxShowIn = int.Parse( _textBoxShowIn.Text );
            textBoxShowOut = int.Parse(_textBoxShowOut.Text );
            textBoxInputEpochs = int.Parse( _textBoxInputEpochs.Text ) ;
            textBoxInputBlock = int.Parse( _comboBoxInputBlock.Text );

        }   // end: Window_Loaded

        /// <summary>
        /// Event handler: _InitCheck_Unchecked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _InitCheck_Unchecked( object sender, RoutedEventArgs e )
        {
            initCheck = false;
            DisableUiDataset();
            DisableUiTrainPred();

        }   // end: _InitCheck_Unchecked

        /// <summary>
        /// Event handler: _InitCheck_Checked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _InitCheck_Checked( object sender, RoutedEventArgs e )
        {
            initCheck = true;
            EnableUiDataset();
            EnableUiTrainPred();

        }   // end: _InitCheck_Checked

        /// <summary>
        /// Event handler: _DatasetCheckParable_Checked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _DatasetCheckParable_Checked( object sender, RoutedEventArgs e )
        {
            datasetCheckParable = true;

        }   // end: _DatasetCheckParable_Checked

        /// <summary>
        /// Event handler: _DatasetCheckParable_Unchecked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _DatasetCheckParable_Unchecked( object sender, RoutedEventArgs e )
        {
            datasetCheckParable = false;

        }   // end: _DatasetCheckParable_Unchecked

        /// <summary>
        /// Event handler: _DatasetCheckLoad_Checked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _DatasetCheckLoad_Checked( object sender, RoutedEventArgs e )
        {
            datasetCheckLoad = true;

        }   // end: _DatasetCheckLoad_Checked

        /// <summary>
        /// Event handler: _DatasetCheckLoad_Unchecked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _DatasetCheckLoad_Unchecked( object sender, RoutedEventArgs e )
        {
            datasetCheckLoad = false;

        }   // end: _DatasetCheckLoad_Unchecked

        /// <summary>
        /// Event handler: _TopicCheck_Checked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TopicCheck_Checked( object sender, RoutedEventArgs e )
        {
            _buttonInit.IsEnabled = true;
            _comboBoxTemperature.IsEnabled = true;

        }   // end: _TopicCheck_Checked

        /// <summary>
        /// Event handler: _TopicCheck_Unchecked
        /// </summary>
        /// <param name="sender"></param>
        /// <param name="e"></param>
        private void _TopicCheck_Unchecked( object sender, RoutedEventArgs e )
        {
            _buttonInit.IsEnabled = false;
            _comboBoxTemperature.IsEnabled = false;

        }   // end: _TopicCheck_Unchecked

    }   // end: partial class FFN_ILGPU_Window

}   // end: namespace MatrixFFN

/*
            Action forward = new Action( ( ) =>
            {

            }
                );
            Dispatcher.Invoke( forward );


            Thread workIt = new Thread( ( ) =>
            {

            }
                );
            workIt.Start();

*/