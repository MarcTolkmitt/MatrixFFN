using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;

namespace MatrixFFN.Tools
{
    /// <summary>
    /// Shortcut for 'MessageBox'.
    /// No instance no fuss.
    /// </summary>
    public class Message
    {
        /// <summary>
        /// last edit: 17.12.26
        /// </summary>
        public Version version = new("0.2.0");
        /// <summary>
        /// Shows a 'MessageBox' for convenience.
        /// </summary>
        /// <param name="text"></param>
        /// <param name="owner">the window that is locked while the message is open ( 17.12.26 )</param>
        public static void Show( string text, Window? owner = null )
        {
            if ( owner != null )
                MessageBox.Show( owner, text,
                "Message", MessageBoxButton.OK, MessageBoxImage.Error );
            else
                MessageBox.Show( text,
                "Message", MessageBoxButton.OK, MessageBoxImage.Error );

        }   // end: Show

    }   // end: public class Message

}   // end: namespace MatrixFFN.Tools

